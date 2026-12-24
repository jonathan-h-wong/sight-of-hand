import numpy as np, pandas as pd, trimesh, time, sys
from scipy.spatial import cKDTree
g=np.load('../lcd_m3/gt.npz',allow_pickle=True); keys=list(g['keys'])
occ=pd.read_parquet('occlusion.parquet').set_index('key').occ
rows=[]; t0=time.time()
for i,k in enumerate(keys):
    try: z=np.load(f'../lcd_m3/pts/cons4/{k}.npz')
    except FileNotFoundError: continue
    P=g['obj_pose'][i]; Og=g[f"ycb_{g['ycb'][i]}_v"]@P[:,:3].T+P[:,3]
    dg=cKDTree(Og).query(g['hand_v'][i])[0]*1000; c=dg<5.0   # GT contact at the mesh vertices (dense YCB meshes)
    if c.sum()<3: continue
    H=z['hand_v']; O=z['obj_pts'][::4]; t=cKDTree(O)
    s_true=np.linalg.norm(Og.mean(0))/np.linalg.norm(z['obj_pts'].mean(0))
    def E(s):
        d=s*t.query(H/s)[0]*1000
        return d[c].mean()+0.2*np.maximum(0,2-d[~c]).mean()
    S=np.exp(np.linspace(np.log(0.85),np.log(1.15),61)); e=[E(s) for s in S]; b=S[int(np.argmin(e))]
    S2=b*np.exp(np.linspace(-0.006,0.006,25)); e2=[E(s) for s in S2]; s_hat=S2[int(np.argmin(e2))]
    rows.append(dict(key=k,n=int(c.sum()),occ=occ[k],learned=abs(1/s_true-1)*100,contact=abs(s_hat/s_true-1)*100))
    if len(rows)%50==0: print(len(rows), f'{time.time()-t0:.0f}s', flush=True)
d=pd.DataFrame(rows); d.to_parquet('contact_oracle.parquet')
print(len(d),'frames with >=3 GT contact vertices (5 mm)')
print('depth error %%: learned (cons4) median %.2f p90 %.2f | from oracle contact map median %.2f p90 %.2f'%(d.learned.median(),d.learned.quantile(.9),d.contact.median(),d.contact.quantile(.9)))
d['nb']=pd.cut(d.n,[2,10,30,80,800]); print(d.groupby('nb',observed=True)[['learned','contact']].median().round(2).assign(n=d.groupby('nb',observed=True).size()))
d['ob']=pd.cut(d.occ,[0,.2,.4,1],include_lowest=True); print(d.groupby('ob',observed=True)[['learned','contact']].median().round(2))
