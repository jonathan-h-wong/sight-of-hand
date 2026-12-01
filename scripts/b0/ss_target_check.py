"""Stage 1 decoded-occupancy target check (GPU): is the frozen ss decoder's occupancy of the GT latent the GT cells?

The C1 crop train encodings (encode_b0.py --ss-from-dg) keep the stage 1 latent but not its 64^3 cells, so
train_b0.py --occ-target decoded uses decoder(z_gt) > 0 as the occupancy target. The val encodings keep the 1024
latents, whose coordinates are the GT cells: this compares the two on --n val samples and prints IoU, precision and
recall (decoded vs GT) as JSON.

    python ss_target_check.py --val /workspace/val/val --n 200      (run from the Pixal3D root, PX)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

SS = "ss_latents/ss_enc_conv3d_16l8_fp16_64_view"
LAT = "shape_latents/shape_enc_next_dc_f16c32_fp16_1024_view"
DEC = "TencentARC/Pixal3D/ckpts/ss_dec_conv3d_16l8_fp16"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", required=True, help="val encoding root (holds ss_latents/ and shape_latents/)")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    from pixal3d import models
    dec = models.from_pretrained(DEC).cuda().eval()
    if hasattr(dec, "convert_to_fp32"):
        dec.convert_to_fp32()
    dec.float()
    v = Path(a.val)
    keys = sorted(p.name for p in (v / SS).iterdir() if (p / "view00.npz").exists() and (v / LAT / p.name / "view00.npz").exists())
    keys = [keys[i] for i in np.random.default_rng(0).permutation(len(keys))[:a.n]]
    rows = []
    with torch.no_grad():
        for k in keys:
            z = torch.from_numpy(np.load(v / SS / k / "view00.npz")["z"]).float().cuda()[None]
            occ = (dec(z) > 0)[0, 0].cpu().numpy()
            gt = np.zeros((64,) * 3, bool)
            c = np.load(v / LAT / k / "view00.npz")["coords"].astype(int)
            gt[tuple(c.T)] = True
            i = (occ & gt).sum()
            rows.append((i / max((occ | gt).sum(), 1), i / max(occ.sum(), 1), i / max(gt.sum(), 1)))
    r = np.array(rows)
    print(json.dumps({"n": len(r), "iou_mean": float(r[:, 0].mean()), "iou_p5": float(np.percentile(r[:, 0], 5)),
                      "iou_min": float(r[:, 0].min()), "precision": float(r[:, 1].mean()),
                      "recall": float(r[:, 2].mean())}), flush=True)


if __name__ == "__main__":
    main()
