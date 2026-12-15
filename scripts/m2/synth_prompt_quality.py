# INSID3 prompt quality on synthetic training frames (one prompted part dir: <key>.jpg/.png/_ins.png): pixel IoU vs GT
# visible, spill outside GT amodal, prompt box IoU vs GT amodal; compared with the real DexYCB prompt box IoU.
import sys, numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"/home/user/sight-of-hand/scripts/insid3"); sys.path.insert(0,"/home/user/sight-of-hand")
from amodal_from_insid3 import big_components
from box_test import box_of
F="igtrain/f/"
def biou(a,b):
    if a is None or b is None: return 0.0
    a,b=np.array(a,float),np.array(b,float); lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:]); i=np.prod(np.clip(hi-lo,0,None))
    A=lambda x:(x[2]-x[0])*(x[3]-x[1]); return i/(A(a)+A(b)-i)
def one(k):
    ins=np.asarray(Image.open(F+k+"_ins.png"))[...,:2]>127; g=np.asarray(Image.open(F+k+".png"))>127
    out={"key":k}
    for c,p in enumerate(("hand","obj")):
        m=ins[...,c]; vis=g[...,2+c]; amo=g[...,c]
        out[p+"_px"]=m.sum(); out[p+"_vis_iou"]=(m&vis).sum()/max((m|vis).sum(),1)
        out[p+"_spill"]=(m&~amo).sum()/max(m.sum(),1)          # INSID3 pixels outside the GT amodal part
        out[p+"_spill_on_other"]=(m&g[...,1-c]&~amo).sum()/max(m.sum(),1)  # ... that land on the other part
        out[p+"_box_iou"]=biou(box_of(big_components(m)) if m.any() else None, box_of(amo))
    return out
idx=pd.read_parquet(F+"index_part0.parquet")
with ProcessPoolExecutor(8) as ex: d=pd.DataFrame(list(ex.map(one, idx.key, chunksize=64)))
d=d.merge(idx[["key","kind","obj_occluded_by_hand_frac"]],on="key"); d.to_parquet("simins.parquet")
for p in ("hand","obj"):
    print(p, "empty",(d[p+"_px"]==0).mean().round(3), "pixel IoU vs GT visible med",d[p+"_vis_iou"].median().round(2),
          "| spill outside GT amodal mean",d[p+"_spill"].mean().round(3),"(onto other part",d[p+"_spill_on_other"].mean().round(3),")",
          "| prompt box IoU vs GT amodal: mean",d[p+"_box_iou"].mean().round(2),"quantiles",d[p+"_box_iou"].quantile([.1,.25,.5,.75]).round(2).tolist(), "<0.3:",(d[p+"_box_iou"]<0.3).mean().round(3))
print(d.groupby("kind")[["obj_box_iou","obj_spill"]].mean().round(2))
r=pd.read_parquet("m2ig_prompted.parquet").query("prompt=='insid3'")
for p in ("hand","obj"):
    x=r[r.part==p].ins_iou; print("REAL DexYCB",p,"prompt box IoU mean",x.mean().round(2),"quantiles",x.quantile([.1,.25,.5,.75]).round(2).tolist(),"<0.3:",(x<0.3).mean().round(3))
