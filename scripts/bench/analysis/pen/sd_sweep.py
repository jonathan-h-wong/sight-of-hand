"""Penetration via normal-signed distance (works on open meshes and cavities): for each hand point, the nearest object
surface sample q with outward normal n; signed depth = -(p - q).n where positive means inside."""
import numpy as np, trimesh
from scipy.spatial import cKDTree
S = np.exp(np.linspace(-0.08, 0.08, 65))  # 0.25% steps
def prep(O, n=200000):
    trimesh.repair.fix_normals(O)  # consistent outward winding
    p, fi = trimesh.sample.sample_surface(O, n, seed=1)
    return cKDTree(p), p, O.face_normals[fi]
def sweep(hp, O):
    tree, op, on = prep(O)
    out = []
    for s in S:
        q = hp / s
        dk, jk = tree.query(q, k=16, distance_upper_bound=0.05)
        d = dk[:, 0]; ok = np.isfinite(d)
        ins = np.zeros(len(q), bool)
        jj = jk[ok]; qq = q[ok]
        sg = -np.einsum('ikj,ikj->ik', qq[:, None] - op[np.minimum(jj, len(op) - 1)], on[np.minimum(jj, len(op) - 1)]) > 0
        valid = np.isfinite(dk[ok])
        ins[ok] = (sg & valid).sum(1) > 0.75 * valid.sum(1)  # inside only if 3/4 of the 16 nearest samples agree
        dep = np.where(ins, d, 0)  # depth = distance to the surface for inside points
        gap = d[~ins & ok].min() * s if (~ins & ok).any() else np.inf
        out.append((s, ins.mean(), np.quantile(dep, 0.998) * s * 1000, gap * 1000, dep[ins].mean() * s * 1000 if ins.any() else 0.0))
    return np.array(out)
if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'gt':
        z = np.load('../gtdl/gt.npz'); res = {}
        sel = range(len(z['keys'])) if len(sys.argv) < 3 else range(int(sys.argv[2]))
        for i in sel:
            y = int(z['ycb'][i]); P = z['obj_pose'][i]
            O = trimesh.Trimesh(z[f'ycb_{y}_v'] @ P[:, :3].T + P[:, 3], z[f'ycb_{y}_f'], process=False)
            res[str(z['keys'][i])] = sweep(z['hand_v'][i], O)
        np.savez('gt_sd.npz', **res)
    else:
        H = trimesh.load(sys.argv[1], process=False); O = trimesh.load(sys.argv[2], process=False)
        np.save(sys.argv[3], sweep(trimesh.sample.sample_surface(H, 10000, seed=0)[0], O))
