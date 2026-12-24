"""Run a v6 (gap head) checkpoint on a sampled (generated) val split and export per-point contact for metrics and
figures. Compares three contact estimates on the hand/object surface points against the true-depth labels
(gap < thr on the same decoded shapes placed at the true ratio):
  posterior  P(gap < thr) under v6's depth posterior (geometric)
  predicted  P(gap < thr) from the predicted gap alone (no placement)
  sweep_geo  place the shapes at the sweep-only (v2-style) depth and threshold the actual gaps: what contact you get
             without the gap head.
Usage: python -I v6_contact_eval.py CKPT SAMPLED_DIR HAND_GEO OBJ_GEO POINTS_PT OUT.npz [LIMIT]"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sight_of_hand.pair.rho_head import build_head, point_positions  # noqa: E402
from train_rho import geo_table  # noqa: E402

ck, sdir, hg, og, ptf, out = sys.argv[1:7]
lim = int(sys.argv[7]) if len(sys.argv) > 7 else 0
torch.set_num_threads(16)
c = torch.load(ck, map_location="cpu", weights_only=False)
m = build_head(c["args"]); m.load_state_dict(c["model"]); m.eval()
geo_h, geo_o = geo_table(hg), geo_table(og)
P = torch.load(ptf, weights_only=False)
pidx = {k: i for i, k in enumerate(P["keys"])}
keys = sorted(p.stem for p in Path(sdir).glob("*.npz"))
keys = [k for k in keys if k in geo_h and k in geo_o and k in pidx]
if lim:
    keys = keys[::max(1, len(keys) // lim)][:lim]
print(len(keys), "pairs", flush=True)
acc = {k: [] for k in ("lab", "post", "pred", "swp", "gm", "gs", "val", "ph", "po", "mu", "mu_s", "y", "ls")}
B, n = 16, m.n_pt
for s in range(0, len(keys), B):
    ks = keys[s:s + B]
    zs = [np.load(Path(sdir) / f"{k}.npz") for k in ks]
    zh = torch.from_numpy(np.stack([z["z_h"] for z in zs])).float()
    zo = torch.from_numpy(np.stack([z["z_o"] for z in zs])).float()
    Rh = torch.from_numpy(np.stack([geo_h[k][0] for k in ks])); Ro = torch.from_numpy(np.stack([geo_o[k][0] for k in ks]))
    Lh = torch.tensor([geo_h[k][2] for k in ks]); Lo = torch.tensor([geo_o[k][2] for k in ks])
    y = torch.tensor([np.log(geo_o[k][1] / geo_h[k][1]) for k in ks], dtype=torch.float32)
    ii = torch.tensor([pidx[k] for k in ks])
    pts = tuple(P[k][ii] for k in ("pih", "pnh", "pvh", "pio", "pno", "pvo"))
    with torch.no_grad():
        o = m(zh, zo, Rh, Lh, Ro, Lo, pts=pts, y=y, return_all=True)
        ih, _, vh, io, _, vo = pts
        ph, _ = point_positions(ih[:, :n], Rh, Lh, Rh); po, _ = point_positions(io[:, :n], Ro, Lo, Rh)
        rh, _ = point_positions(ih[:, :m.n_ref], Rh, Lh, Rh); ro, _ = point_positions(io[:, :m.n_ref], Ro, Lo, Rh)
        d_s = m.gaps(ph, vh[:, :n], po, vo[:, :n], o["mu_s"][:, None], rh, vh[:, :m.n_ref], ro, vo[:, :m.n_ref])[:, 0]
    for k, v in (("lab", o["lab"]), ("post", o["contact"]), ("pred", o["contact_pred"]), ("swp", (d_s < m.thr).float()),
                 ("gm", o["gm"]), ("gs", o["gs"]), ("val", o["val"]), ("ph", ph), ("po", po), ("mu", o["mu"]),
                 ("mu_s", o["mu_s"]), ("y", y), ("ls", o["ls"])):
        acc[k].append(v.numpy().astype(np.float16 if k not in ("val",) else bool))
    if s % 160 == 0:
        print(s, flush=True)
np.savez_compressed(out, keys=np.array(keys), thr=m.thr, **{k: np.concatenate(v) for k, v in acc.items()})
