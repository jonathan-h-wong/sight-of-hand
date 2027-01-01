"""DexYCB twins inside an Infinigen room (domain-gap probe, eval only; run inside Blender 4.2):

    blender -b <room>/scene.blend -P infinigen_twin.py -- --specs DIR --keys keys.txt --out DIR \\
        [--clutter GLB_DIR] [--samples 64] [--device GPU] [--seed 0]

Each spec (twin_dexycb.py --ig-specs) holds the DexYCB frame's MANO hand (scanned skin), YCB object and a synthetic
arm in the AprilTag frame (table plane z = 0), with the frame's own camera K, R, t. Here that tag frame is put down on
a tabletop of the room (a rigid map: random spot and yaw), so the camera keeps its exact pose relative to the hand and
object and the real frame's GT masks still apply. A placement is kept only if
  - the room has nothing in the hand + object's column but the table surface (the surface right under every point),
  - the camera is in free space (not inside furniture or walls, 8 cm clear), and
  - its line of sight to every sampled hand / object point is clear of room geometry, and
  - (first half of the tries) the view ray through the hand + object centre runs on >= 0.6 m behind it.
Clutter (Objaverse GLBs, M2 train pool) is scattered on the same surface, outside the hand + object footprint and
the arm, and never in front of the hand / object in the image (no occlusion the real GT masks do not have).
Walls, furniture and the table are the room's; the light too, unless --real: then the room gets office lighting (panels on its ceiling,
1.5 m grid) and the film exposure is set so the hand is as bright as in the real frame. Writes <out>/<key>.png and <out>/<room>_placements.jsonl.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cycles_worker as CW  # noqa: E402
import infinigen_tabletop as IT  # noqa: E402


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--keys", required=True, help="text file, one key per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clutter", help="dir of Objaverse GLBs")
    ap.add_argument("--n-clutter", default="4,10")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tries", type=int, default=400)
    ap.add_argument("--real", help="dir of the real frames <key>.jpg + GT masks: ceiling panels + exposure set so the hand "
                                   "is as bright as in its real frame (the room's own dim lights otherwise)")
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


class Z(dict):
    @property
    def files(self):
        return list(self.keys())


def rz(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def cast(sc, dg, o, d, dist):
    hit, loc, nrm, _, ob, _ = sc.ray_cast(dg, Vector(o), Vector(d), distance=dist)
    return hit, loc, nrm, ob


def place(sc, dg, cand, P, C, rng, tries, min_bg=0.6, arm=None):
    """A (spot, yaw, A, b) taking the tag frame onto a free tabletop (x -> A x + b), or None. arm: points along the
    forearm / upper arm; the room must leave the segments from the hand to them free (no arm through a wall)."""
    c0 = np.r_[P[:, :2].mean(0), 0.0]
    top = P[:, 2].max()
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for i in range(tries):
        loc, ob = cand[rng.randrange(len(cand))]
        A = rz(rng.uniform(0, 2 * math.pi))
        b = np.array([loc.x, loc.y, loc.z + 0.001]) - A @ c0
        Pw = P @ A.T + b
        ok = True
        for x, y, _ in Pw:  # the column above the table under the hand / object: only the table
            hit, l2, n2, _ = cast(sc, dg, (x, y, b[2] + top + 0.25), (0, 0, -1), top + 0.6)
            if not hit or abs(l2.z - b[2]) > 0.015 or n2.z < 0.9:
                ok = False
                break
        if not ok:
            continue
        Cw = A @ C + b
        for d in dirs:  # camera in free space
            hit, l2, n2, _ = cast(sc, dg, Cw, d, 50.0)
            if hit and ((l2 - Vector(Cw)).length < 0.08 or n2.dot(Vector(d)) > 0):
                ok = False
                break
        if not ok:
            continue
        for p in Pw:  # line of sight
            v = p - Cw
            n = np.linalg.norm(v)
            hit, *_ = cast(sc, dg, Cw, v / n, n - 0.03)
            if hit:
                ok = False
                break
        if ok and arm is not None and len(arm):
            hc = Pw.mean(0)
            for p in arm @ A.T + b:
                v = p - hc
                n = np.linalg.norm(v)
                hit, *_ = cast(sc, dg, hc, v / max(n, 1e-6), n)
                if hit:
                    ok = False
                    break
        if ok and i < tries // 2:  # first half of the tries: open space behind the hand / object (not a wall)
            v = Pw.mean(0) - Cw
            n = np.linalg.norm(v)
            hit, l2, *_ = cast(sc, dg, Cw, v / n, 50.0)
            ok = not hit or (l2 - Vector(Cw)).length > n + min_bg
        if ok:
            return loc, ob, A, b, i + 1
    return None


def project(K, R, t, X):
    Xc = X @ R.T + t
    uv = Xc[:, :2] / Xc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
    return uv, Xc[:, 2]


def scatter(sc, a, loc, surf_ob, rng, keep, arm, cam, box, dmax):
    """Clutter on the same surface: footprints apart from keep (circles) and the arm, and not in front of the hand /
    object in the image (projected bbox overlapping the hand + object box while nearer than its far side)."""
    # a TRELLIS clutter dir (marker file "metric_zup"): graspkit_prep.py visual.glb files, real size, at rest, z-up;
    # the scene's own objects (held + distractors, by name) are not used again
    metric = (Path(a.clutter) / "metric_zup").exists()
    glbs = [g for g in sorted(Path(a.clutter).glob("*.glb")) if g.stem not in getattr(a, "skip", set())]
    lo, hi = map(int, a.n_clutter.split(","))
    K, R, t = cam
    placed, out = list(keep), []
    dg = bpy.context.evaluated_depsgraph_get()
    for g in rng.sample(glbs, min(len(glbs), rng.randint(lo, hi))):
        try:
            ob = IT.import_glb(g, None if metric else rng.uniform(0.06, 0.28), rng, zup=metric)
        except Exception as e:  # noqa: BLE001 - a broken GLB is skipped
            print("skip", g.name, e)
            continue
        if ob is None:
            continue
        bpy.context.view_layer.update()
        ws = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        rad = max(max(p.x for p in ws) - min(p.x for p in ws), max(p.y for p in ws) - min(p.y for p in ws)) / 2
        cx, cy = sum(p.x for p in ws) / 8, sum(p.y for p in ws) / 8
        zmin = min(p.z for p in ws)
        hgt = max(p.z for p in ws) - zmin
        ok = False
        for _ in range(30):
            r, th = rng.uniform(0.1, 0.6), rng.uniform(0, 2 * math.pi)
            x, y = loc.x + r * math.cos(th), loc.y + r * math.sin(th)
            if any(math.hypot(x - px, y - py) < rad + pr + 0.01 for px, py, pr in placed):
                continue
            if len(arm) and (np.hypot(arm[:, 0] - x, arm[:, 1] - y)[arm[:, 2] < loc.z + hgt + 0.02] < rad + 0.03).any():
                continue
            corners = np.array([[p.x - cx + x, p.y - cy + y, p.z - zmin + loc.z] for p in ws])
            uv, dep = project(K, R, t, corners)
            if (dep > 0.02).all():
                u0, v0 = uv.min(0)
                u1, v1 = uv.max(0)
                if u0 < box[2] and u1 > box[0] and v0 < box[3] and v1 > box[1] and dep.min() < dmax:
                    continue
            flat = True
            for dx, dy in ((0, 0), (rad, 0), (-rad, 0), (0, rad), (0, -rad)):
                hit, l2, n2, o2 = cast(sc, dg, (x + dx, y + dy, loc.z + 0.3), (0, 0, -1), 0.35)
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


def ceiling_z(sc, dg, x, y, z0):
    """The room's ceiling above (x, y): march a ray up through shelves, cabinets and lamps; the last surface facing
    down. None outside the room (no ceiling)."""
    z, top = z0, None
    for _ in range(20):
        hit, l2, n2, _ = cast(sc, dg, (x, y, z), (0, 0, 1), 8.0)
        if not hit:
            break
        if n2.z < -0.5:
            top = l2.z
        z = l2.z + 0.01
    return top


def ceiling_lights(sc, dg, z_table, rng, step=1.5):
    """Office-style lighting for the whole room: 0.6 x 1.2 m panels on the ceiling on a 1.5 m grid (4000-6000 K).
    Returns the light objects."""
    dg = bpy.context.evaluated_depsgraph_get()
    xs, ys = [], []
    for ob in bpy.data.objects:
        if ob.type == "MESH" and not ob.hide_render:
            for c in ob.bound_box:
                w = ob.matrix_world @ Vector(c)
                xs.append(w.x)
                ys.append(w.y)
    k = rng.uniform(4000, 6000)  # rough black-body tint
    col = (1.0, min(1.0, 0.39 * math.log(k / 100) - 0.63), min(1.0, 0.54 * math.log(k / 100 - 10) - 1.19))
    e = rng.uniform(80, 200)
    obs = []
    for x in np.arange(min(xs) + step / 2, max(xs), step):
        for y in np.arange(min(ys) + step / 2, max(ys), step):
            z = ceiling_z(sc, dg, float(x), float(y), z_table)
            if z is None or z < z_table + 0.8:
                continue
            li = bpy.data.lights.new("ceiling", "AREA")
            li.shape, li.size, li.size_y, li.energy, li.color = "RECTANGLE", 0.6, 1.2, e, col
            ob = bpy.data.objects.new("ceiling", li)
            ob.location = (float(x), float(y), z - 0.02)  # area lights shine down (-z)
            sc.collection.objects.link(ob)
            obs.append(ob)
    return obs


def expose(sc, a, key, rng, iters=3):
    """Film exposure (EV) so the hand (the real frame's GT mask; hand + object if no hand) is as bright as in the real frame:
    low-res, low-sample probe renders. (The whole-frame mean is the wrong target: DexYCB's black tablecloth.)"""
    r = sc.render
    W, H = r.resolution_x // 4, r.resolution_y // 4
    real = img(Path(a.real) / f"{key}.jpg", W, H)
    m = img(Path(a.real) / f"{key}_hand.png", W, H)[..., 0] > 0.5
    if m.sum() < 4:
        m = sum(img(Path(a.real) / f"{key}_{p}.png", W, H)[..., 0] > 0.5 for p in ("hand", "obj")) > 0
    if m.sum() < 4:
        m[:] = True
    target = luma(real[m])
    full = (r.resolution_percentage, sc.cycles.samples, sc.cycles.use_denoising, r.filepath)
    r.resolution_percentage, sc.cycles.samples, sc.cycles.use_denoising = 25, 16, True
    ev = 0.0
    sc.view_settings.exposure = ev
    for _ in range(iters):
        r.filepath = f"/tmp/igtw_probe_{os.getpid()}.png"  # not in --out (every png there is a twin)
        bpy.ops.render.render(write_still=True)
        cur = luma(img(r.filepath, W, H)[m])
        ev = float(np.clip(ev + 2.2 * math.log2(max(target, 1e-3) / max(cur, 1e-3)), -6, 6))
        sc.view_settings.exposure = ev
    r.resolution_percentage, sc.cycles.samples, sc.cycles.use_denoising, r.filepath = full
    return round(ev, 2)


def img(path, W, H):
    """An image file as (H, W, 3) floats (Blender's own loader: real frame, masks and probe read alike)."""
    im = bpy.data.images.load(str(path))
    im.scale(W, H)
    px = np.empty(len(im.pixels), np.float32)
    im.pixels.foreach_get(px)
    out = px.reshape(H, W, im.channels)[..., :3].copy()
    bpy.data.images.remove(im)
    return out


def luma(px):
    return float((px.reshape(-1, 3) @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean())


def main():
    a = args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = Path(bpy.data.filepath).parent
    room = d.parent.name if d.name == "coarse" else d.name
    sc = IT.setup_render(a)
    sc.render.use_persistent_data = True  # the exposure probes reuse the BVH
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    t0 = time.time()
    cand = IT.spots(sc, step=0.05, ring=0.1)
    print(f"{room}: {len(cand)} spots ({time.time() - t0:.0f}s)", flush=True)
    frame = bpy.data.collections.new("FRAME")
    sc.collection.children.link(frame)
    S = {"frame": frame, "img": {}, "skin": {}, "tmpimg": []}
    cam = bpy.data.objects.new("twin_cam", bpy.data.cameras.new("twin_cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    if a.real and cand:
        z_tab = float(np.median([loc.z for loc, _ in cand]))
        n = len(ceiling_lights(sc, bpy.context.evaluated_depsgraph_get(), z_tab, random.Random(f"{a.seed}:{room}")))
        print(f"{room}: {n} ceiling panels", flush=True)
    keys = [k.strip() for k in open(a.keys) if k.strip()]
    log = open(out / f"{room}_placements.jsonl", "a")
    dg = bpy.context.evaluated_depsgraph_get()
    for key in keys:
        rng = random.Random(f"{a.seed}:{key}")
        z = np.load(Path(a.specs) / f"{key}.npz")
        meta = json.loads(str(z["meta"]))
        K, R, t = z["K"], z["R"], z["t"]
        hV, oV = z["hand_V"], z["m0_V"]
        P = np.concatenate([hV[::26], oV[:: max(1, len(oV) // 30)]])  # ~30 hand + ~30 object points
        C = -R.T @ t
        res = place(sc, dg, cand, P, C, rng, a.tries) if cand else None
        if res is None:
            print(f"{room} {key}: no placement", flush=True)
            log.write(json.dumps({"key": key, "room": room, "ok": False}) + "\n")
            log.flush()
            continue
        loc, surf, A, b, ntry = res
        R2, t2 = R @ A.T, t - R @ A.T @ b  # world' -> camera
        Zt = Z({k: z[k] for k in z.files})
        for k in Zt.files:
            if k == "hand_V" or (k.startswith("m") and k.endswith("_V")):
                Zt[k] = np.asarray(z[k], np.float64) @ A.T + b
        CW.add_frame(S, Zt, meta)
        CW.set_camera(cam, K, R2, t2, int(meta["W"]), int(meta["H"]))
        clutter = []
        if a.clutter:
            Pw = np.concatenate([Zt["hand_V"], Zt["m0_V"]])
            uv, dep = project(K, R2, t2, Pw)
            box = (*(uv.min(0) - 12), *(uv.max(0) + 12))
            c = Pw[:, :2].mean(0)
            arm = np.concatenate([Zt[k] for k in Zt.files if k.startswith("m") and k.endswith("_V") and k != "m0_V"]
                                 or [np.zeros((0, 3))])
            rad = float(np.linalg.norm(Pw[:, :2] - c, axis=1).max()) + 0.03
            clutter = scatter(sc, a, loc, surf, rng, [(c[0], c[1], rad)], arm[::7], (K, R2, t2), box, dep.max())
        ev = expose(sc, a, key, rng) if a.real else None
        sc.cycles.seed = rng.randrange(1 << 30)
        sc.render.filepath = str(out / f"{key}.png")
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        for o in clutter:
            bpy.data.objects.remove(o, do_unlink=True)
        CW.clear_frame(S)
        log.write(json.dumps({"key": key, "room": room, "ok": True, "tries": ntry, "spot": list(loc), "ev": ev,
                              "n_clutter": len(clutter), "render_s": round(time.time() - t1, 1)}) + "\n")
        log.flush()
        print(f"{room} {key}: tries {ntry}, clutter {len(clutter)}, {time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
