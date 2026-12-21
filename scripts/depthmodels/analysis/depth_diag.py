"""Is a depth model's hand-object relative depth right? Against GT surface depth on the same mask pixels.
Usage: depth_diag.py FRAMES GT_NPZ PRED_DIR DEPTH_DIR [DEPTH_DIR ...]  -> diag_rows.parquet + printed summary.
Per frame and depth model (all after one global scale that makes the model's hand median equal GT's):
  gap_gt / gap: median object depth minus median hand depth (mm); gap_err = gap - gap_gt
  gap_err_ero: same on eroded masks (5 px from any mask edge)
  local_h / local_o: per-part shape error, median |d*s_part - gt| after aligning each part's median (mm)
  affine_pred / affine_gt: depth ratio when the model's depth is affinely fitted (a*d+b) on the hand pixels to the
    predicted (resp. GT) hand mesh's z-buffer, then object median read through the same fit and centre-corrected.
"""
import sys, glob, numpy as np, pandas as pd, trimesh
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion
F, GT, PRED = sys.argv[1:4]; DEPTHS = sys.argv[4:]
z = np.load(GT); kidx = {k: i for i, k in enumerate(z["keys"])}
pdist = lambda V: float(np.linalg.norm((V.min(0) + V.max(0)) / 2))
surf = lambda V, Fc, n=60000: trimesh.Trimesh(V, Fc, process=False).sample(n) if len(Fc) else V

def zbuf(P, K, H, W):
    u = np.round(P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2]).astype(int); v = np.round(P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (P[:, 2] > 0)
    D = np.full((H, W), np.inf); np.minimum.at(D, (v[ok], u[ok]), P[ok, 2]); return D

rows = []; mf = z["mano_f"]
for jpg in sorted(glob.glob(f"{F}/*.jpg")):
    k = Path(jpg).stem; i = kidx[k]
    lab = np.asarray(Image.open(f"{F}/{k}.png")); H, W = lab.shape; K = np.load(f"{F}/{k}.npz")["K"]
    P = z["obj_pose"][i]; ov = z[f"ycb_{z['ycb'][i]}_v"] @ P[:, :3].T + P[:, 3]; of_ = z[f"ycb_{z['ycb'][i]}_f"]
    hv = z["hand_v"][i]; rho = pdist(ov) / pdist(hv)
    Dh, Do = zbuf(surf(hv, mf), K, H, W), zbuf(surf(ov, of_), K, H, W)
    c1, c2 = np.isfinite(Dh[lab == 1]).mean(), np.isfinite(Dh[lab == 2]).mean()
    if not (np.isfinite(c1) and np.isfinite(c2)): continue
    hl = 1 if c1 > c2 else 2
    mh, mo = lab == hl, lab == 3 - hl
    eh, eo = binary_erosion(mh, iterations=5), binary_erosion(mo, iterations=5)
    G = np.where(mh, Dh, np.where(mo, Do, np.inf))  # GT front surface on mask pixels
    p = np.load(f"{PRED}/{k}.npz"); pv, pov, pof = p["hand_v"].astype(np.float64), p["obj_v"].astype(np.float64), p["obj_f"]
    Dhp, Dop = zbuf(surf(pv, mf), K, H, W), zbuf(surf(pov, pof), K, H, W)
    a_, b_ = Dhp[mh], Dop[mo]; a_, b_ = a_[np.isfinite(a_)], b_[np.isfinite(b_)]
    if len(a_) < 20 or len(b_) < 20: continue
    ch, co = pdist(pv) / np.median(a_), pdist(pov) / np.median(b_)  # centre / front, predicted meshes
    for dd in DEPTHS:
        tag = Path(dd).name; f = Path(dd) / f"{k}.npz"
        if not f.exists(): continue
        q = np.load(f); uv, dep, val = q["uv"].astype(int), q["depth"], q["valid"]
        M = np.full((H, W), np.nan); M[uv[:, 1], uv[:, 0]] = np.where(val, dep, np.nan)
        r = {"key": k, "model": tag, "rho": rho}
        def med(A, m): x = A[m]; x = x[np.isfinite(x)]; return np.median(x) if len(x) > 20 else np.nan
        gh, go, mh_, mo_ = med(G, mh), med(G, mo), med(M, mh), med(M, mo)
        s = gh / mh_
        r["gap_gt"], r["gap"] = (go - gh) * 1e3, (mo_ * s - gh) * 1e3
        r["gap_err"] = r["gap"] - r["gap_gt"]
        s_e = med(G, eh) / med(M, eh)
        r["gap_err_ero"] = (med(M, eo) * s_e - med(G, eo)) * 1e3 - 0  # object error after aligning on eroded hand
        for nm, m in (("h", mh), ("o", mo)):
            ok = m & np.isfinite(G) & np.isfinite(M)
            if ok.sum() > 20:
                sp = np.median(G[ok]) / np.median(M[ok]); r[f"local_{nm}"] = np.median(np.abs(M[ok] * sp - G[ok])) * 1e3
        for nm, T in (("affine_pred", Dhp), ("affine_gt", Dh)):
            ok = mh & np.isfinite(T) & np.isfinite(M)
            if ok.sum() > 50:
                A = np.stack([M[ok], np.ones(ok.sum())], 1); (a, b), *_ = np.linalg.lstsq(A, T[ok], rcond=None)
                oz = med(M, mo) * a + b; hz = np.median(T[ok])
                r[nm] = (oz * co) / (hz * ch)
        r["median_scale"] = (mo_ * co) / (mh_ * ch)
        rows.append(r)
d = pd.DataFrame(rows); d.to_parquet("diag_rows.parquet")
for tag, g in d.groupby("model"):
    big = g[g.gap_gt.abs() > 10]
    print(f"== {tag}  n={len(g)}")
    print(f"  GT gap |median| {g.gap_gt.abs().median():.1f} mm; sign right where |GT gap|>10mm: {(np.sign(big.gap) == np.sign(big.gap_gt)).mean():.2f} (n={len(big)})")
    print(f"  gap error |median| {g.gap_err.abs().median():.1f} mm (p90 {g.gap_err.abs().quantile(.9):.1f}); eroded masks {g.gap_err_ero.abs().median():.1f} mm")
    print(f"  gap error signed median {g.gap_err.median():+.1f} mm; corr(gap, gap_gt) {np.corrcoef(g.gap.fillna(0), g.gap_gt.fillna(0))[0, 1]:.2f}")
    print(f"  local shape error (part-aligned) hand {g.local_h.median():.1f} mm, object {g.local_o.median():.1f} mm")
    for c in ("median_scale", "affine_pred", "affine_gt"):
        e = (g[c] / g.rho - 1).abs() * 100
        print(f"  ratio via {c:13s} median {e.median():.2f}%  p90 {e.quantile(.9):.2f}%")
