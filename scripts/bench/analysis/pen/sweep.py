"""Penetration / gap of the predicted hand vs the predicted object as the object's depth is swept
(object scaled about the camera centre; hand fixed). s = 1 is the predicted placement, s_true = rho_gt / rho_used."""
import sys, os, subprocess, json, numpy as np, trimesh, pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
PITCH = 0.0015
S = np.exp(np.linspace(-0.08, 0.08, 161))  # +-8% in 0.1% steps

def analyse(hand_ply, obj_ply):
    H = trimesh.load(hand_ply, process=False); O = trimesh.load(obj_ply, process=False)
    hp = trimesh.sample.sample_surface(H, 20000, seed=0)[0]
    op = trimesh.sample.sample_surface(O, 80000, seed=1)[0]
    vg = O.voxelized(PITCH)
    sh = vg.matrix
    def hits(a, ax, rev):  # surface seen in this axis direction
        b = np.flip(a, ax) if rev else a
        c = np.maximum.accumulate(b, axis=ax); return np.flip(c, ax) if rev else c
    votes = sum(hits(sh, ax, r).astype(np.int8) for ax in range(3) for r in (0, 1))
    occ = (votes >= 5) | sh  # generated meshes are often open on one face: 5-of-6 vote fill
    edt = ndimage.distance_transform_edt(occ) * PITCH  # depth inside, metres (to boundary)
    inv = np.linalg.inv(vg.transform)
    tree = cKDTree(op)
    lo, hi = O.bounds[0] - 0.03, O.bounds[1] + 0.03
    out = []
    for s in S:
        q = hp / s  # hand in the object's unscaled frame
        near = ((q >= lo) & (q <= hi)).all(1)
        qn = q[near]
        if len(qn) == 0:
            out.append((s, 0.0, 0.0, np.inf, 0.0)); continue
        idx = np.round(trimesh.transform_points(qn, inv)).astype(int)
        ok = ((idx >= 0) & (idx < np.array(occ.shape))).all(1)
        ins = np.zeros(len(qn), bool); dep = np.zeros(len(qn))
        ins[ok] = occ[tuple(idx[ok].T)]; dep[ok] = edt[tuple(idx[ok].T)]
        gap = tree.query(qn[~ins])[0].min() * s if (~ins).any() else 0.0
        out.append((s, ins.sum() / len(hp), dep.max() * s * 1000 if ins.any() else 0.0, gap * 1000, dep[ins].mean() * s * 1000 if ins.any() else 0.0))
    return np.array(out)  # s, pen_frac, pen_max_mm, min_gap_mm

if __name__ == "__main__":
    res = analyse(sys.argv[1], sys.argv[2])
    np.save(sys.argv[3], res)
