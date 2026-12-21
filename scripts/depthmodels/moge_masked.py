"""Monocular geometry models (MoGe-2 / MoGe-3) on benchmark frames: depth on the hand and object pixels.

Inputs  --frames: <key>.jpg (RGB), <key>.png (labels: 0 background, 1 / 2 the two parts), <key>.npz (K).
Output  <out>/<model_tag>/<key>.npz: uv (N,2) int16 pixel coords of labelled pixels, lab (N,) uint8, depth (N,)
        float32 (metres, the model's metric scale), valid (N,) bool; plus fov_x_used. The camera FoV is given from K.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", required=True, help="HF id, e.g. Ruicheng/moge-2-vitl-normal")
    ap.add_argument("--version", required=True, choices=["v2", "v3"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.version == "v2":
        from moge.model.v2 import MoGeModel
    else:
        from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(a.model).cuda().eval()
    tag = a.model.split("/")[-1]
    out = Path(a.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted(p.stem for p in Path(a.frames).glob("*.jpg"))
    for i, k in enumerate(keys):
        if (out / f"{k}.npz").exists():
            continue
        img = np.asarray(Image.open(Path(a.frames) / f"{k}.jpg").convert("RGB"))
        lab = np.asarray(Image.open(Path(a.frames) / f"{k}.png"))
        K = np.load(Path(a.frames) / f"{k}.npz")["K"]
        H, W = img.shape[:2]
        fov_x = float(np.degrees(2 * np.arctan(W / (2 * K[0, 0]))))
        x = torch.tensor(img / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
        with torch.no_grad():
            o = model.infer(x, fov_x=fov_x)
        d = o["depth"].float().cpu().numpy()
        m = o["mask"].cpu().numpy() if "mask" in o else np.isfinite(d)
        vv, uu = np.nonzero(lab > 0)
        np.savez(out / f"{k}.npz", uv=np.stack([uu, vv], 1).astype(np.int16), lab=lab[vv, uu].astype(np.uint8),
                 depth=d[vv, uu].astype(np.float32), valid=m[vv, uu].astype(bool), fov_x_used=fov_x)
        if i % 50 == 0:
            print(f"{tag}: {i}/{len(keys)}", flush=True)
    print(f"{tag}: done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
