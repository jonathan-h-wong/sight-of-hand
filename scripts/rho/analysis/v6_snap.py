import numpy as np
from scipy.spatial import cKDTree
z=np.load('dexs_val.npz'); thr=float(z['thr']); lab=z['lab'].astype(np.float32); val=z['val']; n=lab.shape[1]//2
pred=z['pred'].astype(np.float32); y=z['y'].astype(np.float64); mu=z['mu'].astype(np.float64); mus=z['mu_s'].astype(np.float64)
ph=z['ph'].astype(np.float64); po=z['po'].astype(np.float64); N=len(y)
def auroc(s,t):
    from scipy.stats import rankdata
    r=rankdata(s); p=t.sum(); q=len(t)-p; return (r[t].sum()-p*(p+1)/2)/(p*q)
minlab=np.where(val[:,:n],lab[:,:n],1e3).min(1); touch=minlab<0.5; hover=minlab>2.0; sel=touch|hover
# baselines on the same frames
mg=np.zeros(N); 
for i in range(N):
    if val[i,:n].sum()==0 or val[i,n:].sum()==0: mg[i]=99; continue
    H=ph[i][val[i,:n]]; O=po[i][val[i,n:]]*np.exp(mus[i]); mg[i]=cKDTree(O).query(H)[0].min()*100
tp=np.where(val[:,:n],pred[:,:n],0).max(1)
print('touch/hover AUROC on %d frames: v2 depth + measure min gap %.3f | gap head alone %.3f'%(sel.sum(),auroc(-mg[sel],touch[sel]),auroc(tp[sel],touch[sel])))
# snapping
S=np.exp(np.linspace(-0.05,0.05,201))
def snap(i,w,base):
    H=ph[i]; vh=val[i,:n]
    if vh.sum()==0 or val[i,n:].sum()==0 or w[vh].sum()==0: return base
    O=po[i][val[i,n:]]; t=cKDTree(O)
    best=None
    for s in S:
        r=np.exp(base)*s; d=r*t.query(H/r)[0]*100
        e=(w*d)[vh].sum()/max(w[vh].sum(),1e-6)+0.2*np.maximum(0,0.5-d[vh]).mean()
        if best is None or e<best[0]: best=(e,base+np.log(s))
    return best[1]
pe=lambda a: np.abs(np.exp(a-y)-1)*100
res={}
for nm,W in (('predicted',lambda i:np.where(pred[i,:n]>=(np.sort(pred[i,:n][val[i,:n]])[-20:].min() if val[i,:n].sum() else 2),pred[i,:n],0)),
             ('oracle labels',lambda i:(lab[i,:n]<thr).astype(float))):
    out=np.array([snap(i,W(i),mu[i]) for i in range(N)]); res[nm]=out
e6=pe(mu); 
for g in (0.3,0.5,0.7):
    gate=tp>g
    print(f'gate touch score>{g}: {gate.mean()*100:.0f}% of frames ({touch[gate].mean()*100:.0f}% truly touching) | depth err median v6 {np.median(e6[gate]):.2f}  snapped(pred) {np.median(pe(res["predicted"])[gate]):.2f}  snapped(oracle labels) {np.median(pe(res["oracle labels"])[gate]):.2f} | p90 {np.quantile(e6[gate],.9):.2f}/{np.quantile(pe(res["predicted"])[gate],.9):.2f}')
