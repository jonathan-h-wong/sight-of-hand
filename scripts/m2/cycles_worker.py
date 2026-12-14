"""Blender Cycles worker for the M2 scene builder (synth_scene_build.py --renderer cycles). Runs inside Blender:

    blender -b -noaudio --python cycles_worker.py -- --device GPU --samples 64

and renders scene specs sent one per line on stdin (the path of a spec .npz); after each render it prints
"@@CYCLES@@ OK <png>" or "@@CYCLES@@ ERR <message>" (Blender's own chatter is ignored by the parent).

A spec (world frame, z-up, metres; written by synth_scene_build.cycles_spec) holds
  camera     K (3,3), R, t (world -> OpenCV camera), W, H
  world      hdri path, yaw (rad), strength
  hand       V (778,3), F, UV per face corner (MANO UV layout of the texture), albedo / height texture paths,
             tint (rgb multiplier), sss, roughness, bump
  meshes     arm / sleeve / table meshes: V, F, optional UV + image path, base colour, roughness, sss, sheen
  glbs       placements: GLB path + 4x4 matrix taking GLB (glTF, y-up) coordinates to the world
Materials: Principled BSDF throughout. Skin: scanned albedo (MANO scan baked to MANO UV), subsurface, bump from the
scan's crease relief. GLBs: Blender's glTF importer (base colour, metallic / roughness, normal maps as authored).
Light: the HDRI only (soft shadows, interreflection, occlusion come from path tracing). GLBs are imported once per
worker and instanced (a collection per uid, excluded from the view layer).
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


DEVICE = arg("--device", "GPU")
SAMPLES = int(arg("--samples", "64"))
CACHE = int(os.environ.get("CYC_GLB_CACHE") or arg("--glb-cache", "48"))
GLTF_TO_BL = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # importer: (x, y, z) -> (x, -z, y)


def say(msg):
    sys.stdout.write(f"@@CYCLES@@ {msg}\n")
    sys.stdout.flush()


def setup():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    if DEVICE == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        kinds = [os.environ["CYC_KIND"]] if os.environ.get("CYC_KIND") else ["OPTIX", "CUDA"]
        for kind in kinds:
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == kind]
                if devs:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    break
            except Exception:
                continue
        cy.device = "GPU"
    else:
        cy.device = "CPU"
    cy.samples = SAMPLES
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    cy.denoiser = os.environ.get("CYC_DENOISER", "OPENIMAGEDENOISE")
    cy.denoising_use_gpu = os.environ.get("CYC_DENOISE_GPU", "1") == "1"
    if os.environ.get("CYC_THREADS"):
        sc.render.threads_mode, sc.render.threads = "FIXED", int(os.environ["CYC_THREADS"])
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = 6, 3, 3, 4
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.blur_glossy = 1.0
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.resolution_percentage = 100
    lib = bpy.data.collections.new("LIB")
    sc.collection.children.link(lib)
    bpy.context.view_layer.layer_collection.children["LIB"].exclude = True
    frame = bpy.data.collections.new("FRAME")
    sc.collection.children.link(frame)
    w = bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    mp = nt.nodes.new("ShaderNodeMapping")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], nt.nodes["Background"].inputs["Color"])
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    return {"lib": lib, "frame": frame, "env": env, "map": mp, "bg": nt.nodes["Background"], "cam": co,
            "glb": {}, "img": {}, "skin": {}, "tmpimg": []}


def alive(x):
    """False once Blender has freed the datablock (the GLB cache's orphan purge also frees images and materials not
    in use by the current frame)."""
    try:
        x.name
        return True
    except ReferenceError:
        return False


def image(S, path, colorspace):
    key = (path, colorspace)
    if key not in S["img"] or not alive(S["img"][key]):
        im = bpy.data.images.load(path, check_existing=True)
        im.colorspace_settings.name = colorspace
        S["img"][key] = im
    return S["img"][key]


def glb_collection(S, path):
    if path in S["glb"]:
        S["glb"][path]["t"] = time.time()
        return S["glb"][path]["col"]
    if len(S["glb"]) >= CACHE:  # evict the least recently used
        old = min(S["glb"], key=lambda k: S["glb"][k]["t"])
        col = S["glb"].pop(old)["col"]
        for o in list(col.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(col)
        bpy.ops.outliner.orphans_purge(do_recursive=True)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path, import_shading="NORMALS", merge_vertices=False)
    new = [o for o in bpy.data.objects if o not in before]
    col = bpy.data.collections.new(f"glb_{len(S['glb'])}_{os.path.basename(path)}")
    S["lib"].children.link(col)
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        if o.type == "LIGHT" or o.type == "CAMERA":  # GLB-authored lights / cameras: drop
            bpy.data.objects.remove(o, do_unlink=True)
    S["glb"][path] = {"col": col, "t": time.time()}
    return col


def skin_material(S, alb, hgt, uvname="UV"):
    key = (alb, hgt)
    if key in S["skin"] and alive(S["skin"][key]):
        return S["skin"][key]
    m = bpy.data.materials.new("skin")
    m.use_nodes = True
    nt, N = m.node_tree, m.node_tree.nodes
    bs = N["Principled BSDF"]
    ta = N.new("ShaderNodeTexImage")
    ta.image = image(S, alb, "sRGB")
    tint = N.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs["Factor"].default_value = 1.0
    tint.name = "tint"
    nt.links.new(ta.outputs["Color"], tint.inputs[6])
    nt.links.new(tint.outputs[2], bs.inputs["Base Color"])
    th = N.new("ShaderNodeTexImage")
    th.image = image(S, hgt, "Non-Color")
    sub = N.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.5
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 2 * 0.0015  # bake_hand_textures.HMAX
    bump = N.new("ShaderNodeBump")
    bump.name = "bump"
    bump.inputs["Distance"].default_value = 1.0
    nt.links.new(th.outputs["Color"], sub.inputs[0])
    nt.links.new(sub.outputs[0], mul.inputs[0])
    nt.links.new(mul.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    bs.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    bs.inputs["Subsurface Scale"].default_value = 0.004
    S["skin"][key] = m
    return m


def flat_material(name, colour, rough, sss=0.0, sheen=0.0, spec=0.5, image_=None, noise=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt, N = m.node_tree, m.node_tree.nodes
    bs = N["Principled BSDF"]
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Specular IOR Level"].default_value = spec
    if sss > 0:
        bs.inputs["Subsurface Weight"].default_value = sss
        bs.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
        bs.inputs["Subsurface Scale"].default_value = 0.004
    if sheen > 0:
        bs.inputs["Sheen Weight"].default_value = sheen
    if image_ is not None:
        t = N.new("ShaderNodeTexImage")
        t.image = image_
        nt.links.new(t.outputs["Color"], bs.inputs["Base Color"])
    elif noise > 0:  # mottled albedo (skin on the forearm, cloth)
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 40.0
        nz.inputs["Detail"].default_value = 6.0
        mix = N.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = noise
        mix.inputs[6].default_value = (*colour, 1.0)
        nt.links.new(nz.outputs["Color"], mix.inputs[7])
        nt.links.new(mix.outputs[2], bs.inputs["Base Color"])
    else:
        bs.inputs["Base Color"].default_value = (*colour, 1.0)
    return m


def mesh_object(S, name, V, F, UV=None, smooth=True, subsurf=0):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V, np.float64).tolist(), [], np.asarray(F, np.int64).tolist())
    me.update()
    if UV is not None:
        uv = me.uv_layers.new(name="UV")
        uv.data.foreach_set("uv", np.asarray(UV, np.float32).ravel())
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(name, me)
    S["frame"].objects.link(ob)
    if subsurf:
        md = ob.modifiers.new("sub", "SUBSURF")
        md.levels = md.render_levels = subsurf
    return ob


def clear_frame(S):
    for o in list(S["frame"].objects):
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if data is not None and data.users == 0 and isinstance(data, bpy.types.Mesh):
            bpy.data.meshes.remove(data)
    for m in list(bpy.data.materials):
        if m.users == 0 and m.name.startswith(("arm", "sleeve", "table")):
            bpy.data.materials.remove(m)
    for im in S["tmpimg"]:  # per-frame images (table textures)
        bpy.data.images.remove(im)
    S["tmpimg"].clear()


def render(S, spec_path):
    z = np.load(spec_path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    clear_frame(S)
    sc0 = bpy.context.scene  # transparent film (RGBA) for compositing over a photo; a shadow-catcher plane keeps shadows
    sc0.render.film_transparent = bool(meta.get("transparent", False))
    sc0.render.image_settings.color_mode = "RGBA" if meta.get("transparent") else "RGB"
    sc = bpy.context.scene
    W, H = int(meta["W"]), int(meta["H"])
    sc.render.resolution_x, sc.render.resolution_y = W, H
    set_camera(S["cam"], z["K"], z["R"], z["t"], W, H)
    # world
    S["env"].image = image(S, meta["hdri"], "Linear Rec.709")
    S["map"].inputs["Rotation"].default_value[2] = float(meta["yaw"])
    S["bg"].inputs["Strength"].default_value = float(meta["strength"])
    add_frame(S, z, meta)
    sc.cycles.seed = int(meta.get("seed", 0))
    sc.render.filepath = meta["out"]
    bpy.ops.render.render(write_still=True)
    return meta["out"]


def set_camera(cam, K, R, t, W, H):
    """OpenCV (x right, y down, z forward) world->camera R, t -> Blender camera (looks down -z, y up)."""
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.lens = K[0, 0] * 36.0 / W
    cam.data.shift_x = -(K[0, 2] - W / 2) / W
    cam.data.shift_y = (K[1, 2] - H / 2) / W
    cam.data.clip_start, cam.data.clip_end = 0.02, 50.0
    Rc = R.T @ np.diag([1.0, -1.0, -1.0])
    C = -R.T @ t
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Rc, C
    cam.matrix_world = Matrix(M.tolist())


def add_frame(S, z, meta):
    """The spec's hand, meshes and GLB placements, into S["frame"]."""
    # hand (MANO, scanned skin)
    if "hand_V" in z.files:
        hm = meta["hand"]
        ob = mesh_object(S, "hand", z["hand_V"], z["hand_F"], z["hand_UV"], subsurf=1)
        mat = skin_material(S, hm["albedo"], hm["height"])
        bs = mat.node_tree.nodes["Principled BSDF"]
        mat.node_tree.nodes["tint"].inputs[7].default_value = (*hm["tint"], 1.0)
        bs.inputs["Subsurface Weight"].default_value = hm["sss"]
        bs.inputs["Roughness"].default_value = hm["rough"]
        mat.node_tree.nodes["bump"].inputs["Strength"].default_value = hm["bump"]
        ob.data.materials.append(mat)
    # plain meshes: arm, sleeve, table
    for i, m in enumerate(meta["meshes"]):
        uv = z[f"m{i}_UV"] if f"m{i}_UV" in z.files else None
        ob = mesh_object(S, f"{m['name']}{i}", z[f"m{i}_V"], z[f"m{i}_F"], uv, smooth=m.get("smooth", True))
        img = None
        if m.get("image") and m.get("image_tmp"):
            img = bpy.data.images.load(m["image"], check_existing=False)
            img.pack()  # the builder deletes the file after the render
            S["tmpimg"].append(img)
        elif m.get("image"):
            img = image(S, m["image"], "sRGB")
        ob.data.materials.append(flat_material(m["name"], tuple(m["colour"]), m["rough"], m.get("sss", 0.0),
                                               m.get("sheen", 0.0), m.get("spec", 0.5), img, m.get("noise", 0.0)))
        if m.get("shadow_catcher"):
            ob.is_shadow_catcher = True
    # GLB placements (held object, distractors, occluders)
    for i, g in enumerate(meta["glbs"]):
        col = glb_collection(S, g["path"])
        e = bpy.data.objects.new(f"inst{i}", None)
        e.instance_type = "COLLECTION"
        e.instance_collection = col
        e.matrix_world = Matrix(np.asarray(g["M"], np.float64).tolist()) @ GLTF_TO_BL.inverted()
        S["frame"].objects.link(e)


def main():
    S = setup()
    say("READY")
    for line in sys.stdin:
        p = line.strip()
        if not p:
            continue
        if p == "QUIT":
            break
        try:
            t0 = time.time()
            out = render(S, p)
            say(f"OK {out} {time.time() - t0:.2f}")
        except Exception as e:
            import traceback
            say("ERR " + (repr(e) + " " + traceback.format_exc()[-400:]).replace("\n", " | "))


if __name__ == "__main__":
    main()
