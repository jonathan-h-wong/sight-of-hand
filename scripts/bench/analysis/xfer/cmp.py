import pandas as pd, numpy as np, glob, subprocess, os
J='s3://xray-hands/work/b0/jobs'
def get(pat, out):
    if not os.path.exists(out):
        subprocess.run(f"aws s3 cp --quiet {pat} {out}", shell=True)
    return pd.read_parquet(out) if os.path.exists(out) else None
M=[('obj CD','obj','chamfer','cascade512',-1),('hand CD','hand','chamfer','cascade512',-1),('obj F@5','obj','f@5','cascade512',1),
   ('obj IoU','obj','ss/iou','ss',1),('hand IoU','hand','ss/iou','ss',1),('contact mm','obj','contact/err_mm','cascade512',-1)]
rng=np.random.default_rng(0)
def per(d,part,col,mode): return d[(d.part==part)&(d['mode']==mode)].drop_duplicates('key').set_index('key')[col]
def rho(d): x=d[d.part=='rho'].drop_duplicates('key').set_index('key'); return 100*(x.rho_learned/x.rho_gt-1).abs()
for ds,n in [('ho3d',3),('hoi4d',2),('arctic',3),('oakink',3)]:
    m3=pd.concat([d for i in range(n) if (d:=get(f'{J}/m3hb2_{ds}_{i}/out/eval_{ds}_learned/rows.parquet', f'm3_{ds}_{i}.parquet')) is not None])
    s0=get(f'{J}/xfer_s0_{ds}/out/eval_{ds}_learned/rows.parquet', f's0_{ds}.parquet')
    if s0 is None: print(ds,'missing'); continue
    print(f'\n== {ds}')
    print(f"{'metric':11s} {'DexYCB-only':>11s} {'multi-data':>10s} | DexYCB-only - multi [95% CI]  multi better")
    for nm,part,col,mode,sg in M+[('rho err %',None,None,None,-1)]:
        a=rho(s0) if part is None else per(s0,part,col,mode); b=rho(m3) if part is None else per(m3,part,col,mode)
        k=a.dropna().index.intersection(b.dropna().index); a,b=a[k],b[k]; d=(a-b).values
        bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
        print(f"{nm:11s} {a.median():11.3f} {b.median():10.3f} | {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]  {100*np.mean(sg*(b-a)>0):3.0f}%  (n={len(k)})")
