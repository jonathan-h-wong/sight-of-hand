# Box agreement of the synthetic prompted heads with the real-trained head on DexYCB box-test val (per-frame eval_rows
# parquets of each head in the cwd): IoU between the heads, correlation of per-frame GT IoU, 1.5x-padded coverage.
import pandas as pd, numpy as np
from scipy.stats import pearsonr, spearmanr
TD={'840412060917','841412060263','932122060857','932122060861'}
R={h:pd.read_parquet(h+'.parquet').query("prompt=='insid3'").set_index(['key','part']) for h in ['prompted_amodal_v2','m2v2_prompted','m2v3_prompted','m2ig_prompted']}
G=R['m2ig_prompted'].gt_box
ok=lambda x: x is not None and len(x)==4
def iou(a,b):
    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:]); i=np.prod(np.clip(hi-lo,0,None))
    A=lambda x:(x[2]-x[0])*(x[3]-x[1]); return i/(A(a)+A(b)-i)
def pad(b,f):
    c=(b[:2]+b[2:])/2; s=(b[2:]-b[:2])*f/2; return np.r_[c-s,c+s]
def cover(b,g):
    lo=np.maximum(b[:2],g[:2]); hi=np.minimum(b[2:],g[2:]); return np.prod(np.clip(hi-lo,0,None))/np.prod(g[2:]-g[:2])
re=R['prompted_amodal_v2']
rows=[]
for h in ['m2v2_prompted','m2v3_prompted','m2ig_prompted']:
  s=R[h]; idx=s.index.intersection(re.index)
  for k in idx:
    a,b=re.box[k],s.box[k]
    if not(ok(a) and ok(b)) or k not in G.index: continue
    a,b,g=np.array(a,float),np.array(b,float),np.array(G[k],float)
    rows.append(dict(head=h,key=k[0],part=k[1],top=k[0].split('__')[2] in TD,
      agree=iou(a,b), agree15=iou(pad(a,1.5),pad(b,1.5)), iou_real=re.iou[k], iou_syn=s.iou[k],
      cov15_real=cover(pad(a,1.5),g)>=0.95, cov15_syn=cover(pad(b,1.5),g)>=0.95,
      covfrac_syn=cover(pad(b,1.5),g), side_ratio=np.sqrt(np.prod(b[2:]-b[:2])/np.prod(a[2:]-a[:2]))))
d=pd.DataFrame(rows)
for (h,p),e in d.groupby(['head','part']):
  print(f"{h:15s} {p:4s} n{len(e)} | box IoU real-vs-syn med {e.agree.median():.2f} mean {e.agree.mean():.2f} (padded1.5 {e.agree15.mean():.2f}) | "
        f"corr of per-frame GT IoU r={pearsonr(e.iou_real,e.iou_syn)[0]:.2f} rho={spearmanr(e.iou_real,e.iou_syn)[0]:.2f} | "
        f"cov15 real {e.cov15_real.mean():.2f} syn {e.cov15_syn.mean():.2f} (GT frac in syn crop {e.covfrac_syn.mean():.3f}) | crop side syn/real med {e.side_ratio.median():.2f}")
e=d[d['head']=='m2ig_prompted']
print(e.groupby(['top','part'])[['agree','cov15_real','cov15_syn','side_ratio']].mean().round(3))
d.to_parquet('agree.parquet')
for p in ['hand','obj']:
  x=e[e.part==p]; b=x[x.agree<0.3]
  print(p,'agree<0.3:',len(b),'of',len(x),' real right(iou>.5)',(b.iou_real>.5).sum(),' syn right',(b.iou_syn>.5).sum(), ' both wrong',((b.iou_real<=.5)&(b.iou_syn<=.5)).sum())
  print('  agree quantiles',x.agree.quantile([.1,.25,.5,.75]).round(2).tolist())
  print('  real-vs-GT IoU quantiles',x.iou_real.quantile([.1,.25,.5,.75]).round(2).tolist())
  print('  syn-vs-GT IoU quantiles',x.iou_syn.quantile([.1,.25,.5,.75]).round(2).tolist())
