"""Preview DexYCB-style tabletop shots inside an Infinigen-Indoors room (run inside Blender 4.2):

    blender -b <scene.blend> -P infinigen_tabletop.py -- --out DIR [--ycb MODELS_DIR] [--n-cams 6] [--device GPU]

Finds tabletop spots geometrically (Infinigen 2.0 names its objects generically): rays cast down from 1.4 m on a 5 cm
grid; a spot is a hit facing up at 0.6-1.2 m (tables, desks, counters; not sofas or beds) whose 8 cm neighbourhood is flat and on the same object. Puts one YCB
object on each chosen spot, and renders it with Cycles from cameras placed like DexYCB's (0.55-1.1 m away, 20-55 deg down, 640x480,
fx ~ 616). Also renders Infinigen's own camera. Cameras whose line of sight to the spot is blocked are skipped.
With --clutter, 6-12 Objaverse objects (M2 train pool, 6-28 cm) are scattered on the same surface around the spot.
Writes DIR/<room>__cam<i>.png and DIR/<room>__own.png.
"""
import argparse
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

SURF = ("table", "counter", "desk", "island", "sideboard", "dresser", "cabinet")
YCB = ["003_cracker_box", "004_sugar_box", "005_tomato_soup_can", "006_mustard_bottle", "010_potted_meat_can",
       "021_bleach_cleanser", "024_bowl", "025_mug", "035_power_drill", "019_pitcher_base"]


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ycb")
    ap.add_argument("--n-cams", type=int, default=6)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clutter", help="dir of Objaverse GLBs (M2 train pool) scattered around each spot")
    ap.add_argument("--n-clutter", default="6,12")
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def setup_render(a):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 640, 480, 100
    sc.render.image_settings.file_format = "PNG"
    if a.device == "GPU":
        pr = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                pr.compute_device_type = kind
                pr.get_devices()
                if any(d.type == kind for d in pr.devices):
                    for d in pr.devices:
                        d.use = d.type == kind
                    sc.cycles.device = "GPU"
                    print("render device", kind, flush=True)
                    break
            except TypeError:
                continue
    return sc


def spots(sc, step=0.05, ring=0.08):
    """Flat upward-facing points 0.6-1.2 m high with an 8 cm flat ring on the same object: (location, object)."""
    dg = bpy.context.evaluated_depsgraph_get()
    xs, ys = [], []
    for ob in bpy.data.objects:
        if ob.type == "MESH" and not ob.hide_render:
            for c in ob.bound_box:
                w = ob.matrix_world @ Vector(c)
                xs.append(w.x)
                ys.append(w.y)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    def down(x, y):
        hit, loc, nrm, _, ob, _ = sc.ray_cast(dg, Vector((x, y, 1.4)), Vector((0, 0, -1)), distance=1.2)
        return (loc, ob) if hit and nrm.z > 0.95 and 0.6 < loc.z < 1.2 else (None, None)

    out = []
    nx, ny = int((x1 - x0) / step), int((y1 - y0) / step)
    for i in range(nx):
        for j in range(ny):
            loc, ob = down(x0 + i * step, y0 + j * step)
            if loc is None:
                continue
            ok = True
            for dx, dy in ((ring, 0), (-ring, 0), (0, ring), (0, -ring)):
                l2, o2 = down(loc.x + dx, loc.y + dy)
                if l2 is None or o2 != ob or abs(l2.z - loc.z) > 0.01:
                    ok = False
                    break
            if ok:
                out.append((loc, ob))
    return out


def import_glb(path, size, rng, zup=False):
    """GLB as one object scaled so its longest side is `size` m (None: as stored), random yaw. zup: the file's
    coordinates are already z-up metres (graspkit_prep.py visual.glb), undo the importer's y-up conversion."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    if not meshes:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.parent = None
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if zup:
        from mathutils import Matrix
        ob.data.transform(Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1))))  # (x, -z, y) -> (x, y, z)
        ob.data.update()
    if size is not None:
        bb = [Vector(c) for c in ob.bound_box]
        ext = max(max(p[k] for p in bb) - min(p[k] for p in bb) for k in range(3))
        ob.scale = (size / max(ext, 1e-6),) * 3
    ob.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi))
    bpy.context.view_layer.update()
    return ob


def scatter(sc, a, loc, surf_ob, rng, keep):
    """Objaverse clutter on the same surface around loc; footprints kept apart (circles)."""
    glbs = sorted(Path(a.clutter).glob("*.glb"))
    lo, hi = map(int, a.n_clutter.split(","))
    placed, out = list(keep), []
    dg = bpy.context.evaluated_depsgraph_get()
    for g in rng.sample(glbs, min(len(glbs), rng.randint(lo, hi))):
        try:
            ob = import_glb(g, rng.uniform(0.06, 0.28), rng)
        except Exception as e:  # noqa: BLE001 - a broken GLB is skipped
            print("skip", g.name, e)
            continue
        if ob is None:
            continue
        ws = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        rad = max(max(p.x for p in ws) - min(p.x for p in ws), max(p.y for p in ws) - min(p.y for p in ws)) / 2
        cx, cy = sum(p.x for p in ws) / 8, sum(p.y for p in ws) / 8
        zmin = min(p.z for p in ws)
        ok = False
        for _ in range(25):
            r, th = rng.uniform(0.08, 0.5), rng.uniform(0, 2 * math.pi)
            x, y = loc.x + r * math.cos(th), loc.y + r * math.sin(th)
            if any(math.hypot(x - px, y - py) < rad + pr + 0.01 for px, py, pr in placed):
                continue
            flat = True
            for dx, dy in ((0, 0), (rad, 0), (-rad, 0), (0, rad), (0, -rad)):
                hit, l2, n2, _, o2, _ = sc.ray_cast(dg, Vector((x + dx, y + dy, loc.z + 0.3)), Vector((0, 0, -1)),
                                                    distance=0.35)
                if not hit or o2 != surf_ob or abs(l2.z - loc.z) > 0.01:
                    flat = False
                    break
            if flat:
                ob.location += Vector((x - cx, y - cy, loc.z - zmin + 0.001))
                placed.append((x, y, rad))
                out.append(ob)
                ok = True
                break
        if not ok:
            bpy.data.objects.remove(ob, do_unlink=True)
    return out


def visible(sc, cam, target, skip):
    dg = bpy.context.evaluated_depsgraph_get()
    d = target - cam
    hit, loc, _, _, ob, _ = sc.ray_cast(dg, cam, d.normalized(), distance=d.length - 0.05)
    return not hit or ob in skip


def place_ycb(a, name, loc, rng):
    p = Path(a.ycb) / name / "textured_simple.obj"
    bpy.ops.wm.obj_import(filepath=str(p), forward_axis="Y", up_axis="Z")
    ob = bpy.context.selected_objects[0]
    mat = bpy.data.materials.new(name)  # the .mtl import comes out untextured; build it from texture_map.png
    mat.use_nodes = True
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(p.parent / "texture_map.png"), check_existing=True)
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.5
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    ob.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi))
    bpy.context.view_layer.update()
    zmin = min((ob.matrix_world @ Vector(c)).z for c in ob.bound_box)
    ob.location = (loc.x, loc.y, ob.location.z + loc.z - zmin + 0.001)
    return ob


def main():
    a = args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = Path(bpy.data.filepath).parent
    room = d.parent.name if d.name == "coarse" else d.name  # Infinigen 1.0: <room>/coarse/scene.blend; 2.0: <room>/scene.blend
    sc = setup_render(a)
    own = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if own:
        sc.camera = own[0]
        sc.render.filepath = str(out / f"{room}__own.png")
        bpy.ops.render.render(write_still=True)
    cand = spots(sc)
    print(f"{len(cand)} tabletop spots on {len({id(o) for _, o in cand})} objects", flush=True)
    cam_data = bpy.data.cameras.new("tabletop")
    cam_data.lens_unit = "FOV"
    cam_data.angle = 2 * math.atan(320 / 616.0)
    cam_data.clip_start = 0.02
    cam = bpy.data.objects.new("tabletop", cam_data)
    sc.collection.objects.link(cam)
    n, tries = 0, 0
    while cand and n < a.n_cams and tries < 40 * a.n_cams:
        tries += 1
        loc, hit_ob = rng.choice(cand)
        dist, elev, yaw = rng.uniform(0.55, 1.1), math.radians(rng.uniform(20, 55)), rng.uniform(0, 2 * math.pi)
        target = loc + Vector((0, 0, 0.08))
        c = target + dist * Vector((math.cos(elev) * math.cos(yaw), math.cos(elev) * math.sin(yaw), math.sin(elev)))
        obj = place_ycb(a, rng.choice(YCB), loc, rng) if a.ycb else None
        if not visible(sc, c, target, {obj, hit_ob}):
            if obj:
                bpy.data.objects.remove(obj, do_unlink=True)
            continue
        clutter = scatter(sc, a, loc, hit_ob, rng, [(loc.x, loc.y, 0.07)]) if a.clutter else []
        cam.location = c
        cam.rotation_euler = (target - c).to_track_quat("-Z", "Y").to_euler()
        sc.camera = cam
        sc.render.filepath = str(out / f"{room}__cam{n}.png")
        bpy.ops.render.render(write_still=True)
        for o in ([obj] if obj else []) + clutter:
            bpy.data.objects.remove(o, do_unlink=True)
        n += 1
    print(f"{room}: {n} tabletop views", flush=True)


if __name__ == "__main__":
    main()
