"""Population variants of sampled stage 1 latents (K seeds per pair, sample_latents.py outputs) for the learned
registration head, plus their shape accuracy against the encoded (GT) latents.

For each pair with all K seeds, per part (hand, object), the K latents are decoded to 64^3 occupancy (frozen ss
decoder) and written back as sample_latents.py-style npz dirs, one per variant:
  reenc        seed 0 decoded and re-encoded unchanged (control: the re-encode alone moves a latent towards the
               encoded-latent style the head saw for GT shapes)
  vote_tXX     voxel majority vote: a cell is kept if at least XX% of the K samples fill it, re-encoded
  medoid       the sample whose occupancy has the highest mean IoU with the others (no re-encode)
  pair_i_j     hand of seed i with object of seed j (i != j; mix and match, no re-encode)
Also writes shapes.parquet: per (key, part, variant) IoU with the GT occupancy (decoded encoded latent), and the
per-cell vote fraction maps (votes/<key>.npz, uint8 count of samples filling each cell) for the touch analysis.

    python build_population.py --name dexycb --gt-hand ROOT --gt-obj ROOT --seeds d0,d1,d2,d3 --out OUT
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.pair.ss_decoder import SSDecoder, SSEncoder  # noqa: E402

SS_NAME = "ss_enc_conv3d_16l8_fp16_64_view"


def iou(a, b):
    u = (a | b).sum((-1, -2, -3)).float()
    return ((a & b).sum((-1, -2, -3)).float() / u.clamp(min=1)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gt-hand", required=True, help="encoded hand root (<root>/val/ss_latents/<SS>/<key>/view00.npz)")
    ap.add_argument("--gt-obj", required=True)
    ap.add_argument("--seeds", required=True, help="comma list of sample_latents.py out dirs (<dir>/val/<key>.npz)")
    ap.add_argument("--thresholds", default="0.25,0.5,0.75")
    ap.add_argument("--split", default="val", help="split dir under the seed and GT roots (val / train)")
    ap.add_argument("--no-pairs", action="store_true", help="skip the hand x object pairings (large K)")
    ap.add_argument("--vote-ks", default="", help="also 50%% votes over the first k seeds, e.g. 4,8,16 (vote_t50_k<k>)")
    ap.add_argument("--decoder", default="/workspace/ss_dec.safetensors")
    ap.add_argument("--encoder", default="/workspace/ss_enc.safetensors")
    ap.add_argument("--ss-name", default=SS_NAME)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dec, enc = SSDecoder.load(a.decoder).to(dev), SSEncoder.load(a.encoder).to(dev)
    sdirs = [Path(d) / a.split for d in a.seeds.split(",")]
    K = len(sdirs)
    keys = sorted(set.intersection(*[{p.stem for p in d.glob("*.npz")} for d in sdirs]))
    gt_root = {"h": Path(a.gt_hand) / a.split / "ss_latents" / a.ss_name, "o": Path(a.gt_obj) / a.split / "ss_latents" / a.ss_name}
    keys = [k for k in keys if all((gt_root[p] / k / "view00.npz").exists() for p in "ho")]
    ths = [float(t) for t in a.thresholds.split(",")]
    out = Path(a.out)
    vks = [int(x) for x in a.vote_ks.split(",") if x]
    pairs = [] if a.no_pairs else [(i, j) for i, j in itertools.product(range(K), range(K)) if i != j]
    names = ["reenc", "medoid"] + [f"vote_t{int(t * 100)}" for t in ths] + [f"vote_t50_k{k_}" for k_ in vks] + \
            [f"pair_{i}_{j}" for i, j in pairs]
    for v in names:
        (out / f"{a.name}_{v}" / a.split).mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}_votes").mkdir(parents=True, exist_ok=True)
    print(f"{a.name}: {len(keys)} pairs with all {K} seeds and GT latents", flush=True)
    rows = []
    with torch.no_grad():
        for n, k in enumerate(keys):
            zs = [np.load(d / f"{k}.npz") for d in sdirs]
            res, votes = {}, {}
            for p, part in (("h", "z_h"), ("o", "z_o")):
                z = torch.from_numpy(np.stack([s[part] for s in zs]).astype(np.float32)).to(dev)
                gt = dec(torch.from_numpy(np.load(gt_root[p] / k / "view00.npz")["z"].astype(np.float32))[None].to(dev)) > 0
                occ = dec(z) > 0  # (K, 64, 64, 64)
                cnt = occ.sum(0)
                votes[p] = cnt.to(torch.uint8).cpu().numpy()
                pair_iou = np.array([[iou(occ[i], occ[j]).item() for j in range(K)] for i in range(K)])
                med = int(np.argmax((pair_iou.sum(1) - 1) / max(K - 1, 1)))
                v_occ = {f"vote_t{int(t * 100)}": cnt >= max(1, int(np.ceil(t * K - 1e-9))) for t in ths}
                for k_ in vks:
                    v_occ[f"vote_t50_k{k_}"] = occ[:k_].sum(0) >= int(np.ceil(0.5 * k_))
                for vn, vo in v_occ.items():
                    if vo.sum() == 0:  # empty vote: fall back to the medoid's occupancy
                        v_occ[vn] = occ[med]
                re = {"reenc": enc(occ[0:1])[0]}
                for vn, vo in v_occ.items():
                    re[vn] = enc(vo[None])[0]
                re["medoid"] = z[med]
                res[p] = {"z": z, "re": re}
                g = gt[0]
                for i in range(K):
                    rows.append({"key": k, "part": p, "variant": f"seed{i}", "iou": iou(occ[i], g).item(),
                                 "cells": int(occ[i].sum())})
                rows.append({"key": k, "part": p, "variant": "medoid", "iou": iou(occ[med], g).item(),
                             "cells": int(occ[med].sum()), "medoid": med, "agree": float(np.median(pair_iou[np.triu_indices(K, 1)]))})
                for vn, vo in v_occ.items():
                    rows.append({"key": k, "part": p, "variant": vn, "iou": iou(vo, g).item(), "cells": int(vo.sum())})
            for vn in ["reenc", "medoid"] + [f"vote_t{int(t * 100)}" for t in ths] + [f"vote_t50_k{k_}" for k_ in vks]:
                np.savez(out / f"{a.name}_{vn}" / a.split / f"{k}.npz", z_h=res["h"]["re"][vn].cpu().numpy().astype(np.float16),
                         z_o=res["o"]["re"][vn].cpu().numpy().astype(np.float16))
            for i, j in pairs:
                if True:
                    np.savez(out / f"{a.name}_pair_{i}_{j}" / a.split / f"{k}.npz", z_h=zs[i]["z_h"], z_o=zs[j]["z_o"])
            np.savez_compressed(out / f"{a.name}_votes" / f"{k}.npz", h=votes["h"], o=votes["o"], K=K)
            if n % 50 == 0:
                print(f"{n + 1}/{len(keys)} {k}", flush=True)
    df = pd.DataFrame(rows)
    df.insert(0, "source", a.name)
    df.to_parquet(out / f"{a.name}_shapes.parquet")
    print(df.groupby(["part", "variant"]).iou.median().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
