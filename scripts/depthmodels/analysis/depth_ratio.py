"""Depth ratio rho = r_obj / r_hand from a depth map on the masked pixels, corrected from front surface to
bounding-box centre with predicted meshes. Usage: depth_ratio.py FRAMES GT_NPZ PRED_DIR [DEPTH_DIR ...] -> table."""
import sys, glob, numpy as np, pandas as pd, trimesh
from pathlib import Path
from PIL import Image
F, GT, PRED = sys.argv[1:4]; DEPTHS = sys.argv[4:]
z = np.load(GT); kidx = {k: i for i, k in enumerate(z["keys"])}
pdist = lambda V: float(np.linalg.norm((V.min(0) + V.max(0)) / 2))

def surf(V, Fc, n=60000):
    if Fc is None: return V
    return trimesh.Trimesh(V, Fc, process=False).sample(n, return_index=False) if len(Fc) else V

def zbuf(P, K, H, W):
    u = np.round(P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2]).astype(int); v = np.round(P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (P[:, 2] > 0)
    D = np.full((H, W), np.inf); np.minimum.at(D, (v[ok], u[ok]), P[ok, 2]); return D

rows = []
mf = z["mano_f"]
for jpg in sorted(glob.glob(f"{F}/*.jpg")):
    k = Path(jpg).stem; i = kidx[k]
    lab = np.asarray(Image.open(f"{F}/{k}.png")); H, W = lab.shape; K = np.load(f"{F}/{k}.npz")["K"]
    P = z["obj_pose"][i]; ov = z[f"ycb_{z['ycb'][i]}_v"] @ P[:, :3].T + P[:, 3]; of_ = z[f"ycb_{z['ycb'][i]}_f"]
    hv = z["hand_v"][i]
    rho = pdist(ov) / pdist(hv)
    # which label is the hand: GT hand z-buffer coverage
    Dh_gt = zbuf(surf(hv, mf), K, H, W); hl = 1 if np.isfinite(Dh_gt[lab == 1]).mean() > np.isfinite(Dh_gt[lab == 2]).mean() else 2
    mh, mo = lab == hl, lab == (3 - hl)
    Do_gt = zbuf(surf(ov, of_), K, H, W)
    p = np.load(f"{PRED}/{k}.npz"); pv, pov, pof = p["hand_v"].astype(np.float64), p["obj_v"].astype(np.float64), p["obj_f"]
    Dh_p, Do_p = zbuf(surf(pv, mf), K, H, W), zbuf(surf(pov, pof), K, H, W)
    def corr(Dh, Do, V_h, V_o):  # centre / visible-front median over the mask pixels the mesh covers
        a, b = Dh[mh], Do[mo]; a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 20 or len(b) < 20: return np.nan, np.nan
        return pdist(V_h) / np.median(a), pdist(V_o) / np.median(b)
    ch_g, co_g = corr(Dh_gt, Do_gt, hv, ov); ch_p, co_p = corr(Dh_p, Do_p, pv, pov)
    r = {"key": k, "rho": rho, "n_h": int(mh.sum()), "n_o": int(mo.sum())}
    # oracle depth map (GT front surface on mask pixels)
    a, b = Dh_gt[mh], Do_gt[mo]; a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    raw = np.median(b) / np.median(a) if len(a) and len(b) else np.nan
    r["gtdepth_raw"], r["gtdepth_corr_gt"], r["gtdepth_corr_pred"] = raw, raw * co_g / ch_g, raw * co_p / ch_p
    for dd in DEPTHS:
        tag = Path(dd).name; f = Path(dd) / f"{k}.npz"
        if not f.exists(): continue
        q = np.load(f); uv, dl, dep, val = q["uv"], q["lab"], q["depth"], q["valid"]
        dh = dep[(dl == hl) & val & np.isfinite(dep)]; do = dep[(dl == 3 - hl) & val & np.isfinite(dep)]
        raw = np.median(do) / np.median(dh) if len(dh) > 20 and len(do) > 20 else np.nan
        r[f"{tag}_raw"], r[f"{tag}_corr"] = raw, raw * co_p / ch_p
        r[f"{tag}_hand_abs"] = np.median(dh) / np.median(Dh_gt[mh][np.isfinite(Dh_gt[mh])]) if len(dh) else np.nan
    rows.append(r)
d = pd.DataFrame(rows); d.to_parquet(sys.stdout.buffer if False else "depth_ratio_rows.parquet")
for c in [c for c in d.columns if c.endswith(("_raw", "_corr", "_corr_gt", "_corr_pred"))]:
    e = (d[c] / d.rho - 1).abs() * 100
    print(f"{c:40s} n {e.notna().sum():4d}  median {e.median():5.2f}%  p75 {e.quantile(.75):5.2f}%  p90 {e.quantile(.9):5.2f}%  <1% {(e < 1).mean():.2f}")
