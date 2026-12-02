"""Can the stage 1 VAE carry a thick shell? GPU; from a Pixal3D checkout.

For N encoded crops per part: GT 64^3 surface occupancy T0 (the stage 1 target, from the 1024 latent coords), and T_k
= T0 dilated k times with a 3x3x3 cube (k = 1, 2: about +1 / +2 voxels each side). Each T_k goes through the frozen
stage 1 encoder (posterior mean) and decoder, D_k = decoder logits > thr. Reports per k:
  rt_iou / rt_precision / rt_recall   D_k vs T_k (does the VAE reproduce the thick shell?)
  thin_recall                         share of T0 inside D_k (does the thick shell still cover the true surface?)
  cells                               |T_k|, |D_k|
  latent mean / std (over all channels and cells) vs T0's, the distribution shift a stage 1 LoRA would have to absorb
Also, for T0's latent only: decoding at lower thresholds (thr = -1, -2, -3), the inference-only way to thicken.

    python ss_thick_roundtrip.py --enc hand=/workspace/ch/val obj=/workspace/co/val --n 200 --out thick.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_b0 import SS_DEC, SS_ENC  # noqa: E402

LAT = "shape_latents/shape_enc_next_dc_f16c32_fp16_1024_view"


def dilate(x, k):
    for _ in range(k):
        x = (F.max_pool3d(x, 3, 1, 1) > 0).float()
    return x


def stats(d, t):
    i = (d & t).sum().item()
    return i / max((d | t).sum().item(), 1), i / max(d.sum().item(), 1), i / max(t.sum().item(), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enc", nargs="+", required=True, help="part=encoding split dir (holds shape_latents/...1024...)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--ks", default="0,1,2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from pixal3d import models
    torch.set_grad_enabled(False)
    enc = models.from_pretrained(SS_ENC).eval().cuda()
    dec = models.from_pretrained(SS_DEC).eval().cuda()
    edt, ddt = next(enc.parameters()).dtype, next(dec.parameters()).dtype
    ks = [int(k) for k in a.ks.split(",")]
    rows = []
    for spec in a.enc:
        part, root = spec.split("=", 1)
        keys = sorted(p.name for p in (Path(root) / LAT).iterdir() if (p / "view00.npz").exists())
        rng = np.random.default_rng(0)
        keys = [keys[i] for i in rng.permutation(len(keys))[:a.n]]
        print(f"{part}: {len(keys)} crops", flush=True)
        for key in keys:
            c = np.load(Path(root) / LAT / key / "view00.npz")["coords"].astype(np.int64)
            t0 = torch.zeros(1, 1, 64, 64, 64, device="cuda")
            t0[0, 0, c[:, 0], c[:, 1], c[:, 2]] = 1
            z0 = None
            for k in ks:
                tk = dilate(t0, k)
                z = enc(tk.to(edt), sample_posterior=False)
                lg = dec(z.to(ddt)).float()
                d, tb, t0b = lg > 0, tk > 0.5, t0 > 0.5
                iou, prec, rec = stats(d, tb)
                r = {"part": part, "key": key, "k": k, "thr": 0.0, "rt_iou": iou, "rt_precision": prec,
                     "rt_recall": rec, "thin_recall": (d & t0b).sum().item() / max(t0b.sum().item(), 1),
                     "cells_target": int(tb.sum()), "cells_decoded": int(d.sum()),
                     "z_mean": float(z.float().mean()), "z_std": float(z.float().std()),
                     "z_absmax": float(z.float().abs().max())}
                if k == 0:
                    z0 = z
                else:
                    r["z_dist_to_thin"] = float((z.float() - z0.float()).pow(2).mean().sqrt())
                rows.append(r)
                if k == 0:
                    for thr in (-1.0, -2.0, -3.0):
                        d2 = lg > thr
                        t1 = dilate(t0, 1) > 0.5
                        rows.append({"part": part, "key": key, "k": 0, "thr": thr,
                                     "thin_recall": (d2 & t0b).sum().item() / max(t0b.sum().item(), 1),
                                     "cells_decoded": int(d2.sum()), "cells_target": int(t0b.sum()),
                                     "rt_precision": (d2 & t0b).sum().item() / max(d2.sum().item(), 1),
                                     "prec_vs_dilated1": (d2 & t1).sum().item() / max(d2.sum().item(), 1)})
        pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    cols = ["rt_iou", "rt_precision", "rt_recall", "thin_recall", "cells_target", "cells_decoded", "z_mean", "z_std",
            "z_dist_to_thin", "prec_vs_dilated1"]
    print(df.groupby(["part", "k", "thr"])[[c for c in cols if c in df]].mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
