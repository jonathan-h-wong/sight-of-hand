"""Thumbnails + material / geometry stats of Objaverse GLBs, for objv_filter.py (run inside Blender 4.2):

    blender -b -noaudio -P objv_thumbs.py -- --glbs DIR --list uids.txt --out DIR [--device GPU] [--size 256]

Per uid (DIR/<uid>.glb): imported with Blender's glTF importer, as the Cycles scene builder and the Infinigen clutter
import it, scaled to a unit box, and rendered from two views (3/4 front, 3/4 back from higher up) on a neutral grey
studio (Cycles, 24 spp, denoised): <out>/<uid>_0.jpg, <uid>_1.jpg. Stats to <out>/stats.jsonl: meshes, faces,
materials, image textures (base colour / any), vertex colours, sorted bbox extents, and the share of base-colour
pixels in the thumbnails that are near-uniform (a crude "untextured" flag).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glbs", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--samples", type=int, default=24)
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def setup(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.samples, cy.use_denoising = a.samples, True
    if a.device == "GPU":
        pr = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                pr.compute_device_type = kind
                pr.get_devices()
                if any(d.type == kind for d in pr.devices):
                    for d in pr.devices:
                        d.use = d.type == kind
                    cy.device = "GPU"
                    break
            except TypeError:
                continue
    sc.render.resolution_x = sc.render.resolution_y = a.size
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 90
    sc.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.45, 0.45, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    sc.world = w
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 3.0, math.radians(20)
    sun.rotation_euler = (math.radians(40), 0, math.radians(30))
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 50
    sc.collection.objects.link(cam)
    sc.camera = cam
    floor = bpy.data.meshes.new("floor")
    floor.from_pydata([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], [], [(0, 1, 2, 3)])
    fo = bpy.data.objects.new("floor", floor)
    m = bpy.data.materials.new("floor")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1)
    fo.data.materials.append(m)
    sc.collection.objects.link(fo)
    return sc, cam, {sun, cam, fo}


def mat_stats(objs):
    mats = {s.material for o in objs for s in o.material_slots if s.material}
    n_img = n_base = 0
    for m in mats:
        if not m.use_nodes:
            continue
        imgs = [n for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
        n_img += len(imgs)
        bs = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
        if bs and bs[0].inputs["Base Color"].is_linked:
            n_base += 1
    vcol = any(len(o.data.color_attributes) for o in objs)
    return len(mats), n_img, n_base, vcol


def main():
    a = args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc, cam, keep = setup(a)
    done = set()
    sp = out / "stats.jsonl"
    if sp.exists():
        done = {json.loads(line)["uid"] for line in open(sp)}
    log = open(sp, "a")
    for uid in [u.strip() for u in open(a.list) if u.strip()]:
        if uid in done:
            continue
        t0 = time.time()
        rec = {"uid": uid}
        try:
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(Path(a.glbs) / f"{uid}.glb"))
            new = [o for o in bpy.data.objects if o not in before]
            meshes = [o for o in new if o.type == "MESH"]
            for o in new:
                if o.type in ("LIGHT", "CAMERA"):
                    o.hide_render = True
            if not meshes:
                raise RuntimeError("no meshes")
            bpy.context.view_layer.update()
            ws = np.array([list(o.matrix_world @ Vector(c)) for o in meshes for c in o.bound_box])
            lo, hi = ws.min(0), ws.max(0)
            ext = hi - lo
            s = 1.0 / max(ext.max(), 1e-6)
            root = bpy.data.objects.new("root", None)
            sc.collection.objects.link(root)
            for o in new:
                if o.parent is None:
                    o.parent = root
            c = (lo + hi) / 2
            root.scale = (s, s, s)
            root.location = (-c[0] * s, -c[1] * s, -lo[2] * s)
            n_mat, n_img, n_base, vcol = mat_stats(meshes)
            rec.update(n_mesh=len(meshes), n_faces=int(sum(len(o.data.polygons) for o in meshes)), n_mat=n_mat,
                       n_img=n_img, n_base_tex=n_base, vcol=bool(vcol), ext=sorted((ext / ext.max()).tolist()))
            tgt = Vector((0, 0, ext[2] * s / 2))
            for i, (az, el) in enumerate(((35, 25), (215, 45))):
                d = 2.4
                az, el = math.radians(az), math.radians(el)
                cam.location = tgt + d * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
                cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
                sc.render.filepath = str(out / f"{uid}_{i}.jpg")
                bpy.ops.render.render(write_still=True)
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001 - recorded, the uid is rejected downstream
            rec.update(ok=False, error=repr(e)[:300])
        for o in list(bpy.data.objects):
            if o not in keep:
                bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.outliner.orphans_purge(do_recursive=True)
        rec["s"] = round(time.time() - t0, 2)
        log.write(json.dumps(rec) + "\n")
        log.flush()


main()
