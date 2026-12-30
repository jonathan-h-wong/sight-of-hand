"""Novel-view test-time augmentation, part 2: stock Pixal3D multi-view stage 1 (64^3 occupancy) from camera A plus
generated views (nvs_views.py), against monocular and real extra cameras. GPU; Pixal3D checkout (run from $PX).

Same frames, cube and metrics as mv_depth_test. Conditions (views given to the stock multi-view model, cameras exact):
  mono      camera A only
  true2/4   A + the 1 / 3 real cameras nearest 60 deg (mv_depth_test's multi-view rows)
  nvs4_5    A + the 4 generated views at 5 deg;  nvs4_10: at 10 deg;  nvs8: all 8;  az4: the 4 azimuth-only views
Variants: fused (one reconstruction of hand + object from the fused matte; relative depth = front_metric) and
separate (hand from the hand-only matte, object from the object-only matte, both in the same cube; relative depth =
object run's object offset - hand run's hand offset). Reconstruction error: symmetric Chamfer (mm, mean of the two
directional mean distances) and F@5mm of the voxel centres against GT surface samples, per part (fused voxels go to
the part of their nearest GT sample).

    python nvs_recon.py --gen GEN_DIR --shards DIR --index index.parquet --lcd-gt gt.npz --mano-obj MANO.obj --n 80 --out OUT
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mv_depth_test as M  # noqa: E402
import nvs_common as NC  # noqa: E402
import nvs_views as NV  # noqa: E402

CONDS = {"mono": [], "nvs4_5": [0, 1, 2, 3], "nvs4_10": [4, 5, 6, 7], "nvs8": list(range(8)), "az4": [0, 1, 4, 5]}


def recon_err(P, G, gpart, want):
    """Voxel centres P vs GT samples G (parts gpart); per wanted part and 'all': Chamfer mm and F@5mm."""
    out = {}
    if len(P) == 0:
        return out
    tg = cKDTree(G)
    dP, iP = tg.query(P)
    ppart = gpart[iP]
    for nm, k in (("hand", 1), ("obj", 2), ("all", None)):
        if k is not None and k not in want:
            continue
        gm = np.isin(gpart, list(want)) if k is None else gpart == k
        pm = np.isin(ppart, list(want)) if k is None else ppart == k
        if pm.sum() < 10:
            continue
        d1 = dP[pm]
        d2 = cKDTree(P[pm]).query(G[gm])[0]
        out[f"cd_{nm}_mm"] = float((d1.mean() + d2.mean()) / 2 * 1000)
        p, r = (d1 < 0.005).mean(), (d2 < 0.005).mean()
        out[f"f5_{nm}"] = float(2 * p * r / (p + r)) if p + r > 0 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="nvs_views.py output dir (gen/gen_<fi>_<variant>.npz)")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--lcd-gt", required=True)
    ap.add_argument("--mano-obj", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--conds", default="", help="comma list of conditions to run (default: all available)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(a.index)
    sel, pick = M.pick_frames(idx, a.n)
    data = M.load_frame_views(sorted(glob.glob(f"{a.shards}/test_*.tar")), list(sel.key))
    gt = np.load(a.lcd_gt, allow_pickle=True)
    HF = M.mano_faces(a.mano_obj)

    import torch
    os.chdir(os.environ.get("PX", "."))
    sys.path.insert(0, os.getcwd())
    from inference_mv import IMAGE_COND_CONFIGS, build_image_cond_model, to_cond_tensor  # noqa: E402
    import pixal3d.pipelines.rembg as rembg

    class _NoRembg:
        def __init__(self, *x, **k):
            pass

        def to(self, *x, **k):
            return self
        cuda = cpu = to
    rembg.BiRefNet = _NoRembg
    from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline  # noqa: E402
    pipe = Pixal3DMVImageTo3DPipeline.from_pretrained("TencentARC/Pixal3D", "pipeline_mv.json")
    pipe.image_cond_model_ss = build_image_cond_model(IMAGE_COND_CONFIGS["ss"])
    pipe.low_vram = False
    pipe.cuda()
    pipe.image_cond_model_ss.cuda()
    seeds = [int(s) for s in a.seeds.split(",")]

    def recon(vv, gA, sd):
        bundle = {"images": {512: torch.stack([to_cond_tensor(x["rgba"], 512) for x in vv])[None]},
                  "transform_matrix": torch.tensor(np.stack([x["T"] for x in vv]), dtype=torch.float32)[None],
                  "camera_angle_x": torch.tensor([x["cax"] for x in vv], dtype=torch.float32)[None],
                  "mesh_scale": float(gA["mesh_scale"])}
        bundle["camera_distance"] = torch.norm(bundle["transform_matrix"][:, :, :3, 3], dim=-1)
        torch.manual_seed(sd)
        cond = pipe.get_proj_cond_ss(bundle, camera_angle_x=bundle["camera_angle_x"],
                                     distance=bundle["camera_distance"], mesh_scale=bundle["mesh_scale"])
        coords = pipe.sample_sparse_structure(cond, 64, 1).cpu().numpy()[:, 1:]
        return M.C.grid_to_cam((coords + 0.5) / 64 - 0.5, gA), coords

    rows, t0 = [], time.time()
    for fi, (seq, frame) in enumerate(pick):
        d = sel[(sel.seq == seq) & (sel.frame == frame)]
        vs = {r.serial: data[r.key] for r in d.itertuples() if r.key in data and "img" in data[r.key]}
        if len(vs) < 4:
            continue
        A, gA, HA, OA, c, views, _ = M.build_views(vs, gt, 60.0)
        fr = M.gt_front(vs[A], HA, OA, HF)
        f = NV.frame_setup(vs, gt, HF)
        G, gpart = f["P"], f["part"]
        r_h = float(np.linalg.norm(HA.mean(0)))
        for variant in ("fused", "hand", "obj"):
            want = {"fused": {1, 2}, "hand": {1}, "obj": {2}}[variant]
            gfile = Path(a.gen) / "gen" / f"gen_{fi:03d}_{variant}.npz"
            gz = np.load(gfile) if gfile.exists() else None
            if gz is not None:
                assert str(gz["seq"]) == seq and int(gz["frame"]) == frame, f"{gfile} is not frame {seq}/{frame}"
            def matte(v, k):
                if variant == "fused":
                    return v["rgba"]
                lab = M.C.crop_image(v["lab"], v["K"], v["geo"], order=0)
                return NC.part_rgba(v["rgba"], lab, k)
            k = min(want)
            vA = dict(views[0], rgba=matte(views[0], k))
            conds = {"mono": [vA]}
            real = [dict(v, rgba=matte(v, k)) for v in views[1:4]]
            if len(real) >= 1:
                conds["true2"] = [vA] + real[:1]
            if len(real) >= 3:
                conds["true4"] = [vA] + real[:3]
            if gz is not None:
                gv = [dict(rgba=NC.to_rgba(gz["imgs"][j], gz["masks"][j]), T=gz["c2w"][j], cax=float(gz["cax"]))
                      for j in range(len(gz["imgs"]))]
                for nm, js in CONDS.items():
                    if js:
                        conds[nm] = [vA] + [gv[j] for j in js]
            for nm, vv in conds.items():
                if a.conds and nm not in a.conds.split(","):
                    continue
                for sd in seeds:
                    P, coords = recon(vv, gA, sd)
                    row = dict(fi=fi, seq=seq, frame=frame, variant=variant, cond=nm, V=len(vv), seed=sd,
                               n_vox=len(P), r_hand=r_h)
                    row.update(M.front_metric(P, fr))
                    row.update(recon_err(P, G, gpart, want))
                    rows.append(row)
                    if fi < 12 and sd == seeds[0]:
                        np.savez_compressed(out / f"vox_{fi:03d}_{variant}_{nm}.npz", coords=coords.astype(np.uint8))
        df = pd.DataFrame(rows)
        df.to_csv(out / "rows.csv", index=False)
        cur = df[(df.fi == fi) & (df.variant == "fused") & (df.seed == seeds[0])].set_index("cond").rel_depth_pct.round(2).to_dict()
        print(f"[{fi + 1}/{len(pick)}] fused rel depth % {cur}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows.csv", index=False)
    summarize(df, out)


def summarize(df, out):
    fu = df[df.variant == "fused"]
    t = fu.groupby("cond").agg(n=("rel_depth_pct", "count"), rel_med=("rel_depth_pct", "median"),
                               rel_mean=("rel_depth_pct", "mean"), rel_p90=("rel_depth_pct", lambda x: x.quantile(0.9)),
                               cd_all=("cd_all_mm", "median"), cd_hand=("cd_hand_mm", "median"),
                               cd_obj=("cd_obj_mm", "median"), f5_all=("f5_all", "median"))
    h = df[df.variant == "hand"].set_index(["fi", "seed", "cond"])
    o = df[df.variant == "obj"].set_index(["fi", "seed", "cond"])
    j = h[["off_hand_mm", "r_hand", "cd_hand_mm", "f5_hand"]].join(o[["off_obj_mm", "cd_obj_mm", "f5_obj"]], how="inner")
    j["rel_sep_pct"] = (j.off_obj_mm - j.off_hand_mm).abs() / 1000 / j.r_hand * 100
    s = j.groupby("cond").agg(n_sep=("rel_sep_pct", "count"), sep_rel_med=("rel_sep_pct", "median"),
                              sep_rel_mean=("rel_sep_pct", "mean"), sep_cd_hand=("cd_hand_mm", "median"),
                              sep_cd_obj=("cd_obj_mm", "median"))
    t = t.join(s, how="outer")
    print(t.round(2).to_string(), flush=True)
    t.round(4).to_csv(out / "summary.csv")
    json.dump(t.round(4).to_dict("index"), open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
