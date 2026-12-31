import sys, numpy as np, trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, '.')
PITCH = 0.0015
S = np.exp(np.linspace(-0.08, 0.08, 161))
def sweep(hp, O, vote=True):
    op = trimesh.sample.sample_surface(O, 80000, seed=1)[0]
    vg = O.voxelized(PITCH); sh = vg.matrix
    if vote:
        def hits(a, ax, rev):
            b = np.flip(a, ax) if rev else a
            c = np.maximum.accumulate(b, axis=ax); return np.flip(c, ax) if rev else c
        occ = (sum(hits(sh, ax, r).astype(np.int8) for ax in range(3) for r in (0, 1)) >= 5) | sh
    else:
        occ = vg.fill().matrix
    edt = ndimage.distance_transform_edt(occ) * PITCH; inv = np.linalg.inv(vg.transform); tree = cKDTree(op)
    out = []
    for s in S:
        q = hp / s
        idx = np.round(trimesh.transform_points(q, inv)).astype(int)
        ok = ((idx >= 0) & (idx < np.array(occ.shape))).all(1)
        ins = np.zeros(len(q), bool); dep = np.zeros(len(q))
        ins[ok] = occ[tuple(idx[ok].T)]; dep[ok] = edt[tuple(idx[ok].T)]
        gap = tree.query(q[~ins])[0].min() * s if (~ins).any() else 0.0
        out.append((s, ins.mean(), dep.max() * s * 1000 if ins.any() else 0.0, gap * 1000, dep[ins].mean() * s * 1000 if ins.any() else 0.0))
    return np.array(out)
z = np.load('../gtdl/gt.npz')
res = {}
for i, k in enumerate(z['keys']):
    y = int(z['ycb'][i]); V = z[f'ycb_{y}_v']; F = z[f'ycb_{y}_f']; P = z['obj_pose'][i]
    O = trimesh.Trimesh(V @ P[:, :3].T + P[:, 3], F, process=False)
    H = z['hand_v'][i]
    res[str(k)] = sweep(H, O, vote=True)
    if i % 50 == 0: print(i, flush=True)
np.savez('gt_res.npz', **res)
