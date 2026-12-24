import numpy as np, pandas as pd, time
from scipy.spatial import cKDTree
g=np.load('../lcd_m3/gt.npz',allow_pickle=True); keys=list(g['keys']); R=g['J_regressor']
occ=pd.read_parquet('occlusion.parquet').set_index('key').occ
rows=[]
for i,k in enumerate(keys):
    try: z=np.load(f'../lcd_m3/pts/cons4/{k}.npz')
    except FileNotFoundError: continue
    P=g['obj_pose'][i]; Og=g[f"ycb_{g['ycb'][i]}_v"]@P[:,:3].T+P[:,3]; Hg=g['hand_v'][i]
    c=cKDTree(Og).query(Hg)[0]*1000<5.0
    if c.sum()<3: continue
    Hp=z['hand_v']; Op=z['obj_pts']; O=Op[::4]; t=cKDTree(O)
    wp, wg = (R@Hp)[0], (R@Hg)[0]
    cp = Op.mean(0)
    # reference: scale about the camera that puts the object at its GT offset from the (predicted) wrist
    tgt = wp + Og.mean(0) - wg
    s_ref = cp@tgt/(cp@cp)
    out=dict(key=k,n=int(c.sum()),occ=occ[k],learned=abs(1/s_ref-1)*100)
    for lab,H in (('contact_pred_hand',Hp),('contact_gt_hand',Hg+(wp-wg))):
        def E(s):
            d=s*t.query(H/s)[0]*1000
            return d[c].mean()+0.2*np.maximum(0,2-d[~c]).mean()
        S=np.exp(np.linspace(np.log(0.85),np.log(1.15),61)); b=S[int(np.argmin([E(s) for s in S]))]
        S2=b*np.exp(np.linspace(-0.006,0.006,25)); sh=S2[int(np.argmin([E(s) for s in S2]))]
        out[lab]=abs(sh/s_ref-1)*100
    rows.append(out)
d=pd.DataFrame(rows); d.to_parquet('contact_oracle_rel.parquet')
cols=['learned','contact_pred_hand','contact_gt_hand']
print(len(d),'frames'); print('median'); print(d[cols].median().round(2).to_string()); print('p90'); print(d[cols].quantile(.9).round(2).to_string())
d['ob']=pd.cut(d.occ,[0,.2,.4,1],include_lowest=True); print(d.groupby('ob',observed=True)[cols].median().round(2))
