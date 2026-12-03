"""Thick-shell stage 1 targets: rewrite an encoding's stage 1 latents in place as dilated surface shells. GPU.

For every ss latent <split>/ss_latents/ss_enc_conv3d_16l8_fp16_64_view/<key>/view00.npz: decode with the frozen
stage 1 decoder (the round trip is exact: scripts/b0/ss_thick_roundtrip.py), dilate the 64^3 occupancy --k times with
a 3x3x3 cube, re-encode (posterior mean), overwrite z. Everything else in the encoding (images, scale json, stage 2
latents, metadata) is untouched, so train.sh / eval jobs use the result as a drop-in encoding. Writes thicken.json
(counts, cell ratios, and on the first --check keys whether decode(encode(thick)) == thick).

    python thicken_ss.py --root /workspace/b0/train --k 1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_b0 import SS_DEC, SS_ENC, SS_NAME  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="split dir holding ss_latents/")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--check", type=int, default=64)
    a = ap.parse_args()
    from pixal3d import models
    torch.set_grad_enabled(False)
    enc = models.from_pretrained(SS_ENC).eval().cuda()
    dec = models.from_pretrained(SS_DEC).eval().cuda()
    edt, ddt = next(enc.parameters()).dtype, next(dec.parameters()).dtype
    files = sorted((Path(a.root) / "ss_latents" / SS_NAME).glob("*/view00.npz"))
    print(f"{len(files)} latents under {a.root}", flush=True)
    thin, thick, exact, t0 = [], [], [], time.time()
    for s in range(0, len(files), a.batch):
        fs = files[s:s + a.batch]
        z = torch.stack([torch.from_numpy(np.load(f)["z"]) for f in fs]).cuda()
        occ = (dec(z.to(ddt)) > 0).float()
        th = occ
        for _ in range(a.k):
            th = (F.max_pool3d(th, 3, 1, 1) > 0).float()
        z2 = enc(th.to(edt), sample_posterior=False)
        if s < a.check:
            back = dec(z2.to(ddt)) > 0
            exact += [bool((back == (th > 0.5)).all(dim=(1, 2, 3, 4))[i]) for i in range(len(fs))]
        for i, f in enumerate(fs):
            np.savez(f, z=z2[i].float().cpu().numpy())
        thin += occ.sum(dim=(1, 2, 3, 4)).tolist()
        thick += th.sum(dim=(1, 2, 3, 4)).tolist()
        if (s // a.batch) % 50 == 0:
            print(f"{s + len(fs)}/{len(files)}, {time.time() - t0:.0f}s", flush=True)
    out = {"root": a.root, "k": a.k, "n": len(files), "thin_cells_mean": float(np.mean(thin)),
           "thick_cells_mean": float(np.mean(thick)), "ratio_mean": float(np.mean(np.array(thick) / np.maximum(thin, 1))),
           "roundtrip_exact": f"{sum(exact)}/{len(exact)}", "seconds": time.time() - t0}
    (Path(a.root) / "thicken.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
