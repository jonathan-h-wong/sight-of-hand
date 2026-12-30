"""Does Pixal3D's stock multi-view model place the hand and object at the right relative depth? GPU; Pixal3D checkout
(run from $PX). Stage 1 only (the 64^3 occupancy), no training, no adapters.

Frames: DexYCB s0 test contact frames (never trained on), all 8 cameras available. Per frame: main camera A (the
camera that sees most of both parts), second camera B (the one whose viewing direction at the hand-object centre is
closest to 60 deg from A's, with both parts visible), and for V = 4 the next two cameras by angle.

One cube around hand + object (oracle placement and size from the GT meshes in A: the question is the RELATIVE depth
of the two parts inside it, not where the cube is). Each camera gets a virtual look-at crop at the cube centre (our C1
crop rule); camera A is the canonical front view, the others are posed in its world frame (relative poses from the
object pose seen by each camera, so no calibration files). Images: the frame matted with the GT modal masks of both
parts (as our evaluation's GT matte), alpha-premultiplied.

Generated voxels -> camera A frame. Metric (front_metric): on camera A's rays, in 4 px bins, the generated front
surface against the GT front surface (z-buffer of the GT meshes, bins kept where the GT modal label agrees); per part
offset = median(z_gen - z_gt); relative depth error = offset_obj - offset_hand, in mm and as % of the hand depth
(comparable to the learned registration's |rho_hat/rho - 1|). The offsets alone also carry the cube placement
(oracle here), so only their difference is the measurement.

    python mv_depth_test.py --shards DIR --lcd-gt gt.npz --index index.parquet --mano-obj MANO_UV_right.obj --n 80 --out OUT
"""
import argparse
import glob
import io
import json
import math
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.b0 import crop as C  # noqa: E402

WM = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # camera-normalized (x, y, z) -> Pixal3D world (x, z, -y)
FB = np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes -> Blender camera axes


def cube_geo(c, V, pad=1.15, N=512):
    """C1-style look-at crop of points V around a given centre c (both in one camera's frame)."""
    R = C.look_at(c)
    r = float(np.linalg.norm(c))
    qn = V @ R.T / r
    L = float(2 * pad * np.abs(qn - [0.0, 0.0, 1.0]).max())
    f = N / L
    return {"R": R, "r": r, "L_n": L, "camera_angle_x": 2 * math.atan(L / 2), "mesh_scale": 1 / L, "N": N,
            "K_crop": np.array([[f, 0, N / 2], [0, f, N / 2], [0, 0, 1.0]]), "centre": c, "pad": pad,
            "side_mm": L * r * 1000}


def c2w(geoA, R_vA2v, o_A):
    """Blender camera-to-world (4x4) in camera A's Pixal3D world of a camera at o_A (A frame) whose OpenCV axes are
    the rows of R_vA2v (A frame -> that camera). For camera A itself this is the canonical front matrix."""
    T = np.eye(4)
    T[:3, :3] = WM @ geoA["R"] @ R_vA2v.T @ FB
    q = geoA["R"] @ o_A / geoA["r"]
    T[:3, 3] = WM @ q + [0.0, -1.0, 0.0]
    return T


def load_frame_views(tars, keys):
    out = {}
    want = set(keys)
    for t in tars:
        with tarfile.open(t) as tf:
            for m in tf:
                k = m.name.rsplit(".", 1)[0]
                if k not in want:
                    continue
                b = tf.extractfile(m).read()
                d = out.setdefault(k, {})
                if m.name.endswith(".jpg"):
                    d["img"] = np.array(Image.open(io.BytesIO(b)).convert("RGB"))
                elif m.name.endswith(".png"):
                    d["lab"] = np.array(Image.open(io.BytesIO(b)))
                elif m.name.endswith(".npz"):
                    z = np.load(io.BytesIO(b), allow_pickle=True)
                    d.update({q: z[q] for q in z.files})
    return out


def pick_frames(idx, n):
    """The test frames (one per sequence first, rng seed 0) and their rows for all 8 cameras."""
    t = idx[(idx.split == "test") & (idx.kind == "contact")]
    grp = t.groupby(["seq", "frame"])
    full = [g for g, d in grp if len(d) == 8 and (d.hand_modal_px > 1500).sum() >= 3 and (d.obj_modal_px > 1500).sum() >= 3]
    rng = np.random.default_rng(0)
    seqs = sorted({s for s, _ in full})
    pick = []
    for s in rng.permutation(seqs):  # one frame per sequence first, then fill
        fr = [g for g in full if g[0] == s]
        pick.append(fr[rng.integers(len(fr))])
    pick = pick[:n]
    print(f"{len(full)} eligible frames, {len(pick)} picked over {len({p[0] for p in pick})} sequences", flush=True)
    sel = t[t.set_index(["seq", "frame"]).index.isin(pick)]
    return sel, pick


def build_views(vs, gt, target_deg):
    """Main camera, cube and posed look-at crops of one frame's synced views (see module doc)."""
    any_v = next(iter(vs.values()))
    yid = int(any_v["ycb"])
    Om = gt[f"ycb_{yid}_v"].astype(np.float64)
    Of = gt[f"ycb_{yid}_f"]
    import trimesh
    mesh = trimesh.Trimesh(Om, Of, process=False)
    Os = np.asarray(trimesh.sample.sample_surface(mesh, 20000, seed=0)[0])
    vis = {s: ((v["lab"] == 1).sum(), (v["lab"] == 2).sum()) for s, v in vs.items()}
    A = max(vs, key=lambda s: min(vis[s]))
    PA = vs[A]["obj_pose"].astype(np.float64)
    HA = vs[A]["hand_v"].astype(np.float64)
    OA = Os @ PA[:, :3].T + PA[:, 3]
    U = np.concatenate([HA, OA])
    c = (U.min(0) + U.max(0)) / 2
    gA = cube_geo(c, U)
    # relative poses: p_v = R_vA p_A + t_vA
    rel = {}
    for s, v in vs.items():
        P = v["obj_pose"].astype(np.float64)
        R_vA = P[:, :3] @ PA[:, :3].T
        rel[s] = (R_vA, P[:, 3] - R_vA @ PA[:, 3])
    def ang(s):
        R_vA, t_vA = rel[s]
        o = -R_vA.T @ t_vA
        u1, u2 = c / np.linalg.norm(c), (c - o) / np.linalg.norm(c - o)
        return math.degrees(math.acos(np.clip(u1 @ u2, -1, 1)))
    others = [s for s in vs if s != A and min(vis[s]) > 800]
    others.sort(key=lambda s: abs(ang(s) - target_deg))
    order = [A] + others
    views = []
    for s in order:
        v = vs[s]
        R_vA, t_vA = rel[s]
        cv = R_vA @ c + t_vA
        Uv = U @ R_vA.T + t_vA
        g = gA if s == A else cube_geo(cv, Uv)
        img = C.crop_image(v["img"], v["K"], g)
        lab = C.crop_image(v["lab"], v["K"], g, order=0)
        rgba = np.concatenate([img, ((lab > 0) * 255).astype(np.uint8)[..., None]], -1)
        o_A = -R_vA.T @ t_vA
        T = c2w(gA, g["R"] @ R_vA, o_A)
        views.append(dict(serial=s, rgba=Image.fromarray(rgba), T=T, cax=g["camera_angle_x"],
                          lab=v["lab"], K=v["K"], R_vA=R_vA, t_vA=t_vA, ang=ang(s) if s != A else 0.0, geo=g))
    labs_all = [(v["lab"], v["K"], rel[s][0], rel[s][1]) for s, v in vs.items()]
    return A, gA, HA, OA, c, views, labs_all


def mano_faces(path):
    f = [[int(t.split("/")[0]) - 1 for t in ln.split()[1:4]] for ln in open(path) if ln.startswith("f ")]
    return np.array(f)


BIN = 4  # px


def zbuf(P, K, H, W, part=None):
    """Per-BIN-px-bin minimum camera z of points P (and which part it came from)."""
    uv = P @ K.T
    u = (uv[:, 0] / uv[:, 2] / BIN).astype(int); v = (uv[:, 1] / uv[:, 2] / BIN).astype(int)
    h, w = H // BIN, W // BIN
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (P[:, 2] > 0)
    z = np.full(h * w, np.inf); i = v[ok] * w + u[ok]
    o = np.argsort(-P[ok, 2])  # far first; later (nearer) writes win
    z[i[o]] = P[ok, 2][o]
    if part is None:
        return z.reshape(h, w)
    pt = np.zeros(h * w, np.int8); pt[i[o]] = part[ok][o]
    return z.reshape(h, w), pt.reshape(h, w)


def gt_front(vA, HA, OA, HF):
    """GT front-surface depth per bin of camera A and the visible part (1 hand, 2 object), checked against the GT
    modal label map (bins whose label majority disagrees with the z-buffer are dropped)."""
    import trimesh
    Hs = np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(HA, HF, process=False), 30000, seed=0)[0])
    P = np.concatenate([Hs, OA]); part = np.r_[np.ones(len(Hs), np.int8), np.full(len(OA), 2, np.int8)]
    H, W = vA["lab"].shape
    z, pt = zbuf(P, vA["K"], H, W, part)
    lab = vA["lab"][:H // BIN * BIN, :W // BIN * BIN].reshape(H // BIN, BIN, W // BIN, BIN)
    lh, lo = (lab == 1).mean((1, 3)), (lab == 2).mean((1, 3))
    pt = np.where((pt == 1) & (lh > 0.75), 1, np.where((pt == 2) & (lo > 0.75), 2, 0))
    return {"z": z, "pt": pt, "K": vA["K"], "H": H, "W": W}


def front_metric(P, fr):
    """Generated front surface vs GT front surface on camera A's rays, per part: offset = median(z_gen - z_gt) over
    the part's bins; relative depth error = offset_obj - offset_hand. A blob or a part at the wrong depth cannot
    score well (unlike any split of the voxels by multi-view masks, which carves the true shape)."""
    zg = zbuf(P, fr["K"], fr["H"], fr["W"])
    out = {}
    for name, k in (("hand", 1), ("obj", 2)):
        m = fr["pt"] == k
        mm = m & np.isfinite(zg)
        out[f"cov_{name}"] = float(mm.sum() / max(m.sum(), 1))
        out[f"off_{name}_mm"] = float(np.median(zg[mm] - fr["z"][mm]) * 1000) if mm.sum() >= 10 else np.nan
    e = out["off_obj_mm"] - out["off_hand_mm"]
    rh = float(np.median(fr["z"][fr["pt"] == 1])) if (fr["pt"] == 1).any() else np.nan
    out.update(rel_depth_mm=float(e), rel_depth_pct=float(abs(e) / 1000 / rh * 100))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--lcd-gt", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--views", default="1,2,4")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--target-deg", type=float, default=60.0)
    ap.add_argument("--mano-obj", required=True, help="MANO_UV_right.obj (faces only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(a.index)
    sel, pick = pick_frames(idx, a.n)
    tars = sorted(glob.glob(f"{a.shards}/test_*.tar"))
    data = load_frame_views(tars, list(sel.key))
    print(f"loaded {len(data)} views", flush=True)
    gt = np.load(a.lcd_gt, allow_pickle=True)
    HF = mano_faces(a.mano_obj)

    import os
    import torch
    os.chdir(os.environ.get("PX", "."))
    sys.path.insert(0, os.getcwd())
    from inference_mv import IMAGE_COND_CONFIGS, build_image_cond_model, to_cond_tensor  # noqa: E402
    import pixal3d.pipelines.rembg as rembg  # masks are given: skip the (gated) matting model, as eval_b0
    class _NoRembg:
        def __init__(self, *a, **k):
            pass
        def to(self, *a, **k):
            return self
        cuda = cpu = to
    rembg.BiRefNet = _NoRembg
    from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline  # noqa: E402
    pipe = Pixal3DMVImageTo3DPipeline.from_pretrained("TencentARC/Pixal3D", "pipeline_mv.json")
    pipe.image_cond_model_ss = build_image_cond_model(IMAGE_COND_CONFIGS["ss"])
    pipe.low_vram = False
    pipe.cuda()
    pipe.image_cond_model_ss.cuda()

    Vs = [int(v) for v in a.views.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    rows, t0 = [], time.time()
    for fi, (seq, frame) in enumerate(pick):
        d = sel[(sel.seq == seq) & (sel.frame == frame)]
        vs = {r.serial: data[r.key] for r in d.itertuples() if r.key in data and "img" in data[r.key]}
        if len(vs) < 4:
            continue
        A, gA, HA, OA, c, views, labs_all = build_views(vs, gt, a.target_deg)
        fr = gt_front(vs[A], HA, OA, HF)
        if fi < 12:
            for j, x in enumerate(views[:4]):
                x["rgba"].save(out / f"view_{fi:03d}_{j}.png")
        yid = int(vs[A]["ycb"])
        for V in Vs:
            if V > len(views):
                continue
            vv = views[:V]
            bundle = {"images": {512: torch.stack([to_cond_tensor(x["rgba"], 512) for x in vv])[None]},
                      "transform_matrix": torch.tensor(np.stack([x["T"] for x in vv]), dtype=torch.float32)[None],
                      "camera_angle_x": torch.tensor([x["cax"] for x in vv], dtype=torch.float32)[None],
                      "mesh_scale": float(gA["mesh_scale"])}
            bundle["camera_distance"] = torch.norm(bundle["transform_matrix"][:, :, :3, 3], dim=-1)
            for sd in seeds:
                torch.manual_seed(sd)
                cond = pipe.get_proj_cond_ss(bundle, camera_angle_x=bundle["camera_angle_x"],
                                             distance=bundle["camera_distance"], mesh_scale=bundle["mesh_scale"])
                coords = pipe.sample_sparse_structure(cond, 64, 1).cpu().numpy()[:, 1:]
                gpts = (coords + 0.5) / 64 - 0.5
                if fi < 12:
                    np.savez_compressed(out / f"vox_{fi:03d}_V{V}_s{sd}.npz", coords=coords.astype(np.uint8), cube=json.dumps(C.to_record(gA)), main=str(A))
                P = C.grid_to_cam(gpts, gA)  # camera A frame, metres
                r = dict(seq=seq, frame=frame, V=V, seed=sd, obj=yid, n_vox=len(P),
                         ang_B=views[1]["ang"] if len(views) > 1 else np.nan, r_hand=float(np.linalg.norm(HA.mean(0))))
                r.update(front_metric(P, fr))
                rows.append(r)
                print(f"[{fi + 1}/{len(pick)}] V={V} s={sd} " + " ".join(f"{k}={v:.2f}" for k, v in r.items()
                      if isinstance(v, float)) + f"  {time.time() - t0:.0f}s", flush=True)
        if fi % 10 == 0:
            pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows.csv", index=False)
    s = df.groupby("V")[["rel_depth_mm", "rel_depth_pct", "off_hand_mm", "off_obj_mm", "cov_hand", "cov_obj"]].agg(
        lambda x: np.nanmedian(np.abs(x)))
    s["pct_mean"] = df.groupby("V").rel_depth_pct.mean()
    s["pct_p90"] = df.groupby("V").rel_depth_pct.quantile(0.9)
    s["n"] = df.groupby("V").rel_depth_pct.count()
    print(s.round(2).to_string(), flush=True)
    json.dump({str(k): v for k, v in s.round(3).to_dict("index").items()}, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
