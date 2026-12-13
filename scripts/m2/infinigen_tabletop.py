"""Preview DexYCB-style tabletop shots inside an Infinigen-Indoors room (run inside Blender 4.2):

    blender -b <scene.blend> -P infinigen_tabletop.py -- --out DIR [--ycb MODELS_DIR] [--n-cams 6] [--device GPU]

Finds support surfaces (tables, counters, desks, islands) by name, ray-casts their top, puts one YCB object on each
chosen spot, and renders it with Cycles from cameras placed like DexYCB's (0.55-1.1 m away, 20-55 deg down, 640x480,
fx ~ 616). Also renders Infinigen's own camera. Cameras whose line of sight to the spot is blocked are skipped.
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


def surfaces():
    """(object, top z, world-space xy footprint) for support furniture, largest first."""
    out = []
    for ob in bpy.data.objects:
        n = ob.name.lower()
        if ob.type != "MESH" or "spawn_asset" not in n or not any(s in n for s in SURF) or ob.hide_render:
            continue
        bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        xs, ys, zs = [p.x for p in bb], [p.y for p in bb], [p.z for p in bb]
        w, d, h = max(xs) - min(xs), max(ys) - min(ys), max(zs)
        if w * d < 0.15 or not 0.4 < h < 1.3:  # tabletop-sized and -high
            continue
        out.append((ob, h, (min(xs), max(xs), min(ys), max(ys))))
    return sorted(out, key=lambda s: -(s[2][1] - s[2][0]) * (s[2][3] - s[2][2]))


def top_hit(sc, x, y, z0):
    dg = bpy.context.evaluated_depsgraph_get()
    hit, loc, nrm, _, ob, _ = sc.ray_cast(dg, Vector((x, y, z0 + 0.5)), Vector((0, 0, -1)), distance=1.0)
    return (loc, ob) if hit and nrm.z > 0.9 else (None, None)


def visible(sc, cam, target, skip):
    dg = bpy.context.evaluated_depsgraph_get()
    d = target - cam
    hit, loc, _, _, ob, _ = sc.ray_cast(dg, cam, d.normalized(), distance=d.length - 0.05)
    return not hit or ob in skip


def place_ycb(a, name, loc, rng):
    p = Path(a.ycb) / name / "textured_simple.obj"
    bpy.ops.wm.obj_import(filepath=str(p), forward_axis="Y", up_axis="Z")
    ob = bpy.context.selected_objects[0]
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
    room = Path(bpy.data.filepath).parent.parent.name or "room"
    sc = setup_render(a)
    own = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if own:
        sc.camera = own[0]
        sc.render.filepath = str(out / f"{room}__own.png")
        bpy.ops.render.render(write_still=True)
    surf = surfaces()
    print(f"{len(surf)} support surfaces: {[s[0].name[:40] for s in surf[:8]]}", flush=True)
    cam_data = bpy.data.cameras.new("tabletop")
    cam_data.lens_unit = "FOV"
    cam_data.angle = 2 * math.atan(320 / 616.0)
    cam_data.clip_start = 0.02
    cam = bpy.data.objects.new("tabletop", cam_data)
    sc.collection.objects.link(cam)
    n, tries = 0, 0
    while surf and n < a.n_cams and tries < 40 * a.n_cams:
        tries += 1
        ob, h, (x0, x1, y0, y1) = surf[(n + tries) % min(len(surf), 4)]
        m = 0.12
        if x1 - x0 < 2 * m or y1 - y0 < 2 * m:
            continue
        loc, hit_ob = top_hit(sc, rng.uniform(x0 + m, x1 - m), rng.uniform(y0 + m, y1 - m), h)
        if loc is None:
            continue
        dist, elev, yaw = rng.uniform(0.55, 1.1), math.radians(rng.uniform(20, 55)), rng.uniform(0, 2 * math.pi)
        target = loc + Vector((0, 0, 0.08))
        c = target + dist * Vector((math.cos(elev) * math.cos(yaw), math.cos(elev) * math.sin(yaw), math.sin(elev)))
        obj = place_ycb(a, rng.choice(YCB), loc, rng) if a.ycb else None
        if not visible(sc, c, target, {obj, hit_ob}):
            if obj:
                bpy.data.objects.remove(obj, do_unlink=True)
            continue
        cam.location = c
        cam.rotation_euler = (target - c).to_track_quat("-Z", "Y").to_euler()
        sc.camera = cam
        sc.render.filepath = str(out / f"{room}__cam{n}.png")
        bpy.ops.render.render(write_still=True)
        if obj:
            bpy.data.objects.remove(obj, do_unlink=True)
        n += 1
    print(f"{room}: {n} tabletop views", flush=True)


main()
