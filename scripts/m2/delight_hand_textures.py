#!/usr/bin/env python3
"""De-light baked MANO scan albedos (bake_hand_textures.py output).

The scan colours carry the scanner's lighting: dark occluded regions between fingers and on the palm, bright
fingertips facing the lamps. Rendered under a new light that reads as dirt and blotches. Here the low-frequency
luminance (normalised Gaussian over the UV cover, sigma ~ a finger width in texels) is divided out, towards the
texture's median, keeping hue and fine detail (creases, nails, knuckle colour). Textures whose shading field is too
uneven to trust (strong residual blotches) are dropped from the index.

  python3 delight_hand_textures.py --src hand_tex_v1 --dst hand_tex_v2 --uv-dir mano_uv
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

import bake_hand_textures as BH


def cover_mask(uv_obj, res):
    vt, f, ft = BH.read_uv_obj(uv_obj)
    m = np.zeros((res, res), np.uint8)
    for tri in vt[ft]:
        cv2.fillConvexPoly(m, np.stack([tri[:, 0] * res, (1 - tri[:, 1]) * res], -1).astype(np.int32), 1)
    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0


def nblur(x, m, sigma):
    num = cv2.GaussianBlur(x * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    return num / np.maximum(den, 1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--uv-dir", required=True)
    ap.add_argument("--sigma", type=float, default=0.025, help="as a fraction of the texture size")
    ap.add_argument("--strength", type=float, default=0.85)
    ap.add_argument("--max-shade", type=float, default=0.45, help="drop textures whose shading field spans more "
                                                                       "than this (log2 p95-p5 / 4)")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src / "index.json").read_text())
    covers, keep = {}, []
    for r in idx:
        alb = cv2.imread(str(src / f"{r['name']}_albedo.png"))[..., ::-1].astype(np.float32) / 255.0
        res = alb.shape[0]
        if (r["side"], res) not in covers:
            covers[r["side"], res] = cover_mask(Path(a.uv_dir) / f"MANO_UV_{r['side']}.obj", res)
        m = covers[r["side"], res]
        lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
        Y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        lY = np.log(np.maximum(Y, 1e-3))
        low = nblur(lY, m, a.sigma * res)
        med = np.median(lY[m])
        shade = low - med
        spread = (np.percentile(shade[m], 95) - np.percentile(shade[m], 5)) / np.log(2) / 4
        out = lin * np.exp(-a.strength * shade)[..., None]
        out = np.clip(out, 0, 1)
        srgb = np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)
        # chroma: shadowed scan regions come out grey, specular ones white; pull low-frequency a*b* to the median hue
        lab = cv2.cvtColor(srgb.astype(np.float32), cv2.COLOR_RGB2LAB)
        for c in (1, 2):
            lab[..., c] -= a.strength * (nblur(lab[..., c], m, a.sigma * res) - np.median(lab[..., c][m]))
        srgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        r = dict(r, shade_spread=float(spread))
        if spread > a.max_shade:
            print(f"drop {r['name']}: shading spread {spread:.2f}")
            continue
        cv2.imwrite(str(dst / f"{r['name']}_albedo.png"), (np.clip(srgb, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
        shutil.copy(src / f"{r['name']}_height.png", dst / f"{r['name']}_height.png")
        keep.append(r)
    (dst / "index.json").write_text(json.dumps(keep, indent=1))
    sp = [r["shade_spread"] for r in keep]
    print(f"kept {len(keep)}/{len(idx)}; shading spread median {np.median(sp):.2f}")


if __name__ == "__main__":
    main()
