"""Known-dimensions depth: rescale a generated object about the camera centre (keeps its projection, changes its depth)
so its size matches the object's real dimensions (the YCB model's axis-aligned box, as a product lookup would give)."""
import numpy as np, sys, os, pandas as pd
g = np.load('gt.npz', allow_pickle=True); keys = list(g['keys'])
def dims_canon(v): return np.sort(v.max(0) - v.min(0))
def dims_pca(p):
    q = p - p.mean(0); _, _, vt = np.linalg.svd(q[::10], full_matrices=False); r = q @ vt.T
    return np.sort(np.percentile(r, 99.5, 0) - np.percentile(r, 0.5, 0))
rows = []
for src in sys.argv[1:]:
    for mode in ('diag', 'max'):
        out = f'pts/size_{src}_{mode}'; os.makedirs(out, exist_ok=True)
        for i, k in enumerate(keys):
            f = f'pts/{src}/{k}.npz'
            if not os.path.exists(f): continue
            z = np.load(f); P = z['obj_pts'].astype(np.float64)
            D = dims_canon(g[f"ycb_{g['ycb'][i]}_v"]); d = dims_pca(P)
            s = np.linalg.norm(D) / np.linalg.norm(d) if mode == 'diag' else D[-1] / d[-1]
            Pg = g[f"ycb_{g['ycb'][i]}_v"] @ g['obj_pose'][i][:, :3].T + g['obj_pose'][i][:, 3]
            cg, cp = np.linalg.norm(Pg.mean(0)), np.linalg.norm(P.mean(0))
            rows.append(dict(src=src, mode=mode, key=k, s=s, err_before=abs(cp / cg - 1) * 100, err_after=abs(s * cp / cg - 1) * 100,
                             hand_off=np.linalg.norm(z['hand_v'].mean(0) - g['hand_v'][i].mean(0)) * 1000))
            np.savez(f'{out}/{k}.npz', hand_v=z['hand_v'], obj_pts=(P * s).astype(np.float32))
d = pd.DataFrame(rows); d.to_parquet('../sizefit/depth_err.parquet')
print(d.groupby(['src', 'mode'])[['err_before', 'err_after', 'hand_off']].median().round(2))
print(d.groupby(['src', 'mode'])[['err_before', 'err_after']].quantile(0.9).round(2))
