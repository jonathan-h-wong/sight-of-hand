#!/usr/bin/env python3
"""Cycles twins of the DexYCB box-test query frames: the same MANO hand, YCB object, pose and camera, rendered.

Domain-gap probes (eval only; nothing here trains on DexYCB). Per query frame (prep_box_test.py layout), from the
b0_dexycb_s0_v1 sample (hand_v, obj_pose, K in the camera frame), the textured YCB model, and the DexYCB calibration
(camera extrinsics and the AprilTag frame = the table plane), two Cycles renders with one scanned skin and one HDRI:

  comp   hand + object over a shadow-catcher table, transparent film, composited over the real photo: real
         background, arm, clutter and camera; rendered hand and object. comp_raw as rendered (the M2 exposure law);
         comp_match scaled so the hand + object region has the photo's mean luminance there.
  hdri   hand + object + synthetic arm + textured table, HDRI background: the synthetic pipeline's look with
         DexYCB's objects, grasps and cameras (vs the m2_scene_v3c Cycles val: Objaverse objects, ForeHOI grasps).
  ig     (--ig-specs) only the scene specs (hand + object + arm in the tag frame, camera) for infinigen_twin.py,
         which puts them on a table in an Infinigen room.

Writes <out>/<mode>/queries/<key>.jpg for mode in comp_raw, comp_match, hdri (GT masks: copy from the box-test data).

    python twin_dexycb.py --data bt --npz bt_npz --ycb ycb/models --calib dxcal/calibration --mano-dir mano/models \\
        --hdri hdri --hand-tex hand_tex --uv-dir hand_tex --blender blender --out twins
"""
import argparse
import glob
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import scene_render as SR
import synth_scene_build as SB

_T = {}


def srgb2lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin2srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _init(a):
    import yaml
    import mano_np
    SB._W.update(hdris=sorted(str(p) for p in Path(a.hdri).glob("*.hdr")), indoor=SB._indoor(a.hdri),
                 skins=SB.HandSkins(a.hand_tex, a.uv_dir))
    if not a.ig_specs:
        SB._W["blender"] = SB.BlenderWorker(a.blender, a.samples, a.device)
    cal = {}
    for p in sorted(glob.glob(f"{a.calib}/extrinsics_*/extrinsics.yml")):
        cal[p.split("extrinsics_")[1].split("/")[0]] = yaml.load(open(p), Loader=yaml.UnsafeLoader)
    _T.update(a=a, cal=cal, faces={s: mano_np.Mano(a.mano_dir, s).faces for s in ("right", "left")}, ycb={})


def tag_in_cam(seq, serial):
    """4x4 camera <- AprilTag (table) frame: the calibration in force when the sequence was recorded."""
    cal = _T["cal"]
    d = cal[max(t for t in cal if t <= seq.split("/")[1])]
    E = np.r_[np.array(d["extrinsics"][str(serial)], np.float64).reshape(3, 4), [[0, 0, 0, 1]]]
    A = np.r_[np.array(d["extrinsics"]["apriltag"], np.float64).reshape(3, 4), [[0, 0, 0, 1]]]
    return np.linalg.inv(E) @ A


def ycb(name):
    if name not in _T["ycb"]:
        import trimesh
        d = Path(_T["a"].ycb) / name
        m = trimesh.load(d / "textured_simple.obj", process=False)
        _T["ycb"][name] = (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64),
                           np.asarray(m.visual.uv, np.float32), str(d / "texture_map.png"))
    return _T["ycb"][name]


def one(row):
    import cv2
    from PIL import Image
    a = _T["a"]
    key = row["key"]
    try:
        rng = np.random.default_rng(zlib.crc32(key.encode()) + a.seed)
        z = np.load(Path(a.npz) / f"{key}.npz")
        K = z["K"].astype(np.float64)
        side = str(z["side"])
        T = tag_in_cam(row["seq"], row["serial"])
        R, t = T[:3, :3], T[:3, 3]                      # camera <- world (world = tag frame, z up, table z = 0)
        w = lambda X: (np.asarray(X, np.float64) - t) @ R  # noqa: E731  camera -> world
        hV, J = w(z["hand_v"]), w(z["joints"])
        hF = _T["faces"][side]
        V0, F0, UV0, tex = ycb(row["grasp_obj"])
        P = z["obj_pose"].astype(np.float64)
        oV = w(V0 @ P[:, :3].T + P[:, 3])
        hs = SB._W["skins"].pick(rng)
        skin = (hs[0], SB._W["skins"].uv_for(hs[0]["tex_side"], hF), hs[2])
        obj = {"name": "obj", "V": oV, "F": F0, "UV": UV0[F0].reshape(-1, 2), "image": tex, "colour": [0.5] * 3,
               "rough": float(rng.uniform(0.3, 0.7)), "spec": 0.5}
        c = np.concatenate([hV, oV])[:, :2].mean(0)
        TV = np.array([[c[0] - 1, c[1] - 1, 0], [c[0] + 1, c[1] - 1, 0], [c[0] + 1, c[1] + 1, 0], [c[0] - 1, c[1] + 1, 0]])
        TF = np.array([[0, 1, 2], [0, 2, 3]])
        if a.ig_specs:  # Infinigen twins: hand + object + arm in the tag frame; the room brings table, light, camera
            ap, ac, *_ = SB.arm_meshes(rng, hV, hF, J, SR.lin_to_srgb(skin[2]))
            sc = {"hand_skin": skin, "hand": (hV, hF), "glbs": [], "cyc": [obj] + ac}
            spec, arr = SB.cycles_spec(sc, None, K, R, t, rng, Path(a.out) / "ig_specs" / f"{key}_tex")
            spec.update(key=key, n_obj_v=len(oV))
            np.savez(Path(a.out) / "ig_specs" / f"{key}.npz", meta=__import__("json").dumps(spec), **arr)
            return {"key": key, "ok": True}
        env = SR.Env(SB.pick_hdri(rng), rng)
        real = np.asarray(Image.open(Path(a.data) / "queries" / f"{key}.jpg").convert("RGB")).astype(np.float32) / 255
        out = {}
        # comp: shadow-catcher table, transparent film, over the photo
        sc = {"hand_skin": skin, "hand": (hV, hF), "glbs": [], "cyc": [
            obj, {"name": "table", "V": TV, "F": TF, "colour": [0.5] * 3, "rough": 0.8, "smooth": False,
                  "shadow_catcher": True}]}
        rgba = SB.cycles_render(sc, env, K, R, t, rng, transparent=True).astype(np.float32) / 255
        al = rgba[..., 3:]
        rgb = SR.degrade(rgba[..., :3] * 255, rng).astype(np.float32) / 255
        out["comp_raw"] = rgb * al + real * (1 - al)
        vis = np.zeros(real.shape[:2], bool)
        for p in ("hand", "obj"):
            vis |= np.asarray(Image.open(Path(a.data) / "queries" / f"{key}_{p}.png")) > 127
        reg = vis & (al[..., 0] > 0.9)
        Y = lambda x: srgb2lin(x) @ np.array([0.2126, 0.7152, 0.0722])  # noqa: E731
        s = Y(real)[reg].mean() / max(Y(rgb)[reg].mean(), 1e-4) if reg.sum() > 50 else 1.0
        rgb_m = lin2srgb(srgb2lin(rgb) * np.clip(s, 0.05, 20))
        out["comp_match"] = rgb_m * al + real * (1 - al)
        # hdri: synthetic arm + textured table + HDRI background
        ap, ac, *_ = SB.arm_meshes(rng, hV, hF, J, SR.lin_to_srgb(skin[2]))
        timg = SB.table_texture(rng, SB._W["hdris"])
        tile = rng.uniform(0.25, 0.7)
        table = {"name": "table", "V": TV, "F": TF, "UV": (TV[:, :2] / tile)[TF].reshape(-1, 2), "image": timg,
                 "colour": [0.5] * 3, "rough": float(rng.uniform(0.35, 0.9)), "spec": 0.4, "smooth": False}
        sc = {"hand_skin": skin, "hand": (hV, hF), "glbs": [], "cyc": [obj, table] + ac}
        out["hdri"] = SR.degrade(SB.cycles_render(sc, env, K, R, t, rng), rng).astype(np.float32) / 255
        q = int(rng.integers(80, 96))
        for m, im in out.items():
            Image.fromarray((np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
                Path(a.out) / m / "queries" / f"{key}.jpg", quality=q)
        return {"key": key, "ok": True, "exp_scale": float(s), "hdri": Path(env.path).name}
    except Exception as e:
        import traceback
        return {"key": key, "ok": False, "error": repr(e) + traceback.format_exc()[-600:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("data", "npz", "ycb", "calib", "mano_dir", "hdri", "hand_tex", "uv_dir", "blender", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ig-specs", action="store_true", help="only write <out>/ig_specs/<key>.npz (infinigen_twin.py)")
    a = ap.parse_args()
    if a.ig_specs:
        (Path(a.out) / "ig_specs").mkdir(parents=True, exist_ok=True)
    for m in () if a.ig_specs else ("comp_raw", "comp_match", "hdri"):
        (Path(a.out) / m / "queries").mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(Path(a.data) / "queries.parquet")
    if a.limit:
        q = q.head(a.limit)
    rows = q[["key", "seq", "serial", "grasp_obj"]].to_dict("records")
    t0, res = time.time(), []
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a,)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, rows)):
            res.append(r)
            if not r["ok"]:
                print(f"[error] {r['key']}: {r['error']}", flush=True)
            if (i + 1) % 50 == 0 or i + 1 == len(rows):
                print(f"{i + 1}/{len(rows)} twins, {sum(not x['ok'] for x in res)} errors, {time.time() - t0:.0f}s",
                      flush=True)
    pd.DataFrame(res).to_parquet(Path(a.out) / "twins.parquet")


if __name__ == "__main__":
    main()
