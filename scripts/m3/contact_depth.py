"""Depth ratio from contact: slide the object along its camera rays (scale about the camera centre, the one freedom a
wrong crop depth leaves) until it touches the hand without penetrating.

Input: the per-frame meshes of an eval_pair run with the object at the hand's depth (--obj-depth hand: rho = 1), so
the object at ratio rho is that mesh's vertices times rho. For each rho on a grid:
  sd(h) = signed distance of each hand surface sample to the nearest object surface sample (+ outside, by the object
          sample's face normal), hand samples within --near of the object only
  pen   = depth of the deepest hand sample inside the object (0 if none), gap = smallest |distance|
  cost  = max(pen, gap): ~0 exactly where the surfaces touch and nothing interpenetrates
Local minima of the cost with cost < --touch are contact solutions; usually one in front of the penetrating range and
one behind it. Pick: the solution nearest a prior rho (registration / union / Molmo3 rows, or 1), and for reference
the one nearest the GT rho (the cue's ceiling once the side is right).

    python contact_depth.py --meshes DIR/<ds> --rows RUN_ROWS.parquet [--prior PRIOR_ROWS.parquet] --out est.parquet
    python contact_depth.py --gt GT.npz --out est_gt.parquet       # the cue on GT meshes (both parts true)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def samples(V, F, n, seed):
    import trimesh
    m = trimesh.Trimesh(V, F, process=False)
    p, fi = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.asarray(p), np.asarray(m.face_normals[fi])


def sweep(hp, op, on, grid, near):
    from scipy.spatial import cKDTree
    out = []
    for rho in grid:
        t = cKDTree(op * rho)
        d, i = t.query(hp)
        sd = np.einsum("ij,ij->i", hp - op[i] * rho, on[i])
        close = d < near
        pen = float(max(0.0, -sd[close].min())) if close.any() else 0.0
        out.append((rho, pen, float(d.min()), int((sd[close] < -0.001).sum()) if close.any() else 0))
    return pd.DataFrame(out, columns=["rho", "pen", "gap", "n_in"])


def solid(points, lo, shape, vox):
    """Surface points -> filled occupancy on a fixed grid (surface dilated one voxel to close holes, then 3D hole
    filling): needs no consistent normals (the decoded meshes are open, double-walled shells)."""
    from scipy.ndimage import binary_dilation, binary_fill_holes
    g = np.zeros(shape, bool)
    ij = np.floor((points - lo) / vox).astype(int)
    ok = np.all((ij >= 0) & (ij < np.array(shape)), 1)
    g[tuple(ij[ok].T)] = True
    surf = binary_dilation(g)
    return binary_fill_holes(surf), surf


def sweep_vox(hp, op, grid, vox=0.002):
    """Overlap volume (mm^3) and contact area (hand surface voxels next to object surface voxels) per rho."""
    from scipy.ndimage import binary_dilation
    allp = np.r_[hp, op * grid.min(), op * grid.max()]
    lo = allp.min(0) - 4 * vox
    shape = tuple(np.ceil((allp.max(0) + 4 * vox - lo) / vox).astype(int))
    hs, hsurf = solid(hp, lo, shape, vox)
    hvol = hs.sum()
    out = []
    for rho in grid:
        os_, osurf = solid(op * rho, lo, shape, vox)
        ov = (hs & os_).sum()
        ct = (hsurf & binary_dilation(osurf)).sum()
        out.append((rho, ov * vox ** 3 * 1e9, int(ct), ov / max(1, min(hvol, os_.sum()))))
    return pd.DataFrame(out, columns=["rho", "overlap_mm3", "contact_vox", "overlap_frac"])


def solutions_vox(sw, max_frac):
    """Contact solutions: on each side of the most-overlapping rho, the rho nearest it whose overlap fraction is
    under max_frac and whose contact is positive (first touch from in front / from behind)."""
    f = sw.overlap_frac.values
    k0 = int(np.argmax(f))
    sol = []
    for rng in (range(k0, -1, -1), range(k0, len(f))):
        for k in rng:
            if f[k] <= max_frac and sw.contact_vox.values[k] > 0:
                sol.append(float(sw.rho.values[k]))
                break
    return sol


def solutions(sw, touch):
    c = np.maximum(sw.pen.values, sw.gap.values)
    sw["cost"] = c
    loc = [k for k in range(len(c)) if (k == 0 or c[k] <= c[k - 1]) and (k == len(c) - 1 or c[k] <= c[k + 1])]
    sol = [sw.rho.values[k] for k in loc if c[k] < touch]
    return sol, sw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meshes")
    ap.add_argument("--rows", help="rows.parquet of the --obj-depth hand run (rho_gt per key)")
    ap.add_argument("--prior", nargs="*", default=[], help="rows with rho_reg / rho_aabb (first found per key)")
    ap.add_argument("--gt", help="bench gt.npz: run the cue on the GT meshes instead")
    ap.add_argument("--lo", type=float, default=0.7)
    ap.add_argument("--hi", type=float, default=1.4)
    ap.add_argument("--step", type=float, default=0.0025)
    ap.add_argument("--near", type=float, default=0.02)
    ap.add_argument("--touch", type=float, default=0.004, help="cost below this (m) counts as touching")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--vox", type=float, default=0.002, help="volumetric mode voxel (m); 0 = signed-normal mode")
    ap.add_argument("--max-frac", type=float, default=0.03, help="overlap fraction (of the smaller solid) allowed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grid = np.arange(a.lo, a.hi + 1e-9, a.step)
    jobs = []
    if a.gt:
        z = np.load(a.gt, allow_pickle=True)
        for i, k in enumerate(z["keys"]):
            P = z["obj_pose"][i]
            ov = z[f"ycb_{int(z['ycb'][i])}_v"] @ P[:, :3].T + P[:, 3]
            rh = np.linalg.norm((z["hand_v"][i].min(0) + z["hand_v"][i].max(0)) / 2)
            ro = np.linalg.norm((ov.min(0) + ov.max(0)) / 2)
            # put the object at the hand's depth (rho = 1), as the hand-depth eval run does
            jobs.append((str(k), (z["hand_v"][i], z["mano_f"]), (ov * rh / ro, z[f"ycb_{int(z['ycb'][i])}_f"]), ro / rh))
    else:
        import trimesh
        R = pd.read_parquet(a.rows)
        rg = R[R.part == "rho"].set_index("key").rho_gt
        d = Path(a.meshes)
        for k, g in rg.items():
            fh, fo = list(d.glob(f"{k}__hand__*.ply")), list(d.glob(f"{k}__obj__*.ply"))
            if not fh or not fo:
                continue
            mh, mo = trimesh.load(fh[0], process=False), trimesh.load(fo[0], process=False)
            jobs.append((k, (np.asarray(mh.vertices), np.asarray(mh.faces)),
                         (np.asarray(mo.vertices), np.asarray(mo.faces)), float(g)))
    prior = {}
    for f in a.prior:
        P = pd.read_parquet(f)
        P = P[P.part == "rho"]
        col = "rho_reg" if "rho_reg" in P else "rho_aabb"
        for k, v in zip(P.key, P[col]):
            if np.isfinite(v):
                prior.setdefault(k, float(v))
    rows = []
    for n, (k, (hv, hf), (ov, of_), rgt) in enumerate(jobs):
        if a.vox:
            hp, _ = samples(hv, hf, 20 * a.n, 0)
            op, _ = samples(ov, of_, 20 * a.n, 1)
            sw = sweep_vox(hp, op, np.arange(a.lo, a.hi + 1e-9, 0.02), a.vox)  # coarse, then refine each side
            sol = []
            for j, s0 in enumerate(solutions_vox(sw, a.max_frac)):
                fine = sweep_vox(hp, op, np.arange(s0 - 0.02, s0 + 0.02 + 1e-9, a.step), a.vox)
                okf = (fine.overlap_frac <= a.max_frac) & (fine.contact_vox > 0)
                if okf.any():  # front side (first solution): the largest rho still clear; back side: the smallest
                    sol.append(float(fine.rho[okf].max() if j == 0 else fine.rho[okf].min()))
                else:
                    sol.append(s0)
            sw["cost"] = sw.overlap_frac
        else:
            hp, _ = samples(hv, hf, a.n, 0)
            op, on = samples(ov, of_, 4 * a.n, 1)
            sol, sw = solutions(sweep(hp, op, on, grid, a.near), a.touch)
        pr = prior.get(k, 1.0)
        r = {"key": k, "rho_gt": rgt, "prior": pr, "n_sol": len(sol), "sols": str(np.round(sol, 4).tolist()),
             "min_cost": float(sw.cost.min()), "max_overlap_frac": float(sw.cost.max())}
        if sol:
            r["rho_contact"] = float(min(sol, key=lambda s: abs(s - pr)))
            r["rho_contact_oracle"] = float(min(sol, key=lambda s: abs(s - rgt)))
        else:
            r["rho_contact"] = r["rho_contact_oracle"] = float(sw.rho.values[int(np.argmin(sw.cost.values))])
        rows.append(r)
        if n % 10 == 0:
            print(f"{n + 1}/{len(jobs)} {k}: gt {rgt:.3f} prior {pr:.3f} sols {r['sols']}", flush=True)
    E = pd.DataFrame(rows)
    for c in ("prior", "rho_contact", "rho_contact_oracle"):
        e = (E[c] / E.rho_gt - 1).abs() * 100
        print(f"{c:20s} |err|% median {e.median():.2f}  p90 {e.quantile(.9):.2f}  n {e.notna().sum()}")
    E.to_parquet(a.out)


if __name__ == "__main__":
    main()
