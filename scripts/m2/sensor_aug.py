"""Camera / sensor augmentation for clean Cycles renders: make them look like a consumer RGB-D camera's colour stream.

Chain (each step's strength drawn at random per image): defocus blur, optional linear motion blur, exposure and
white-balance gains in linear light, a soft camera tone curve, Poisson-Gaussian sensor noise (shot + read, with a
little chroma noise), vignetting, resolution loss (down / up sample) and JPEG compression. Geometry is untouched,
so the masks stay aligned.

    python sensor_aug.py --images a.jpg b.jpg --real r.jpg --out sensor_aug.jpg     # side-by-side preview
"""
import argparse

import cv2
import numpy as np


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def sensor_aug(img, rng=None, strength=1.0):
    """img: uint8 HxWx3 RGB -> uint8 HxWx3 RGB."""
    rng = np.random.default_rng() if rng is None else rng
    s = strength
    H, W = img.shape[:2]
    x = srgb_to_lin(img.astype(np.float32) / 255.0)
    # optics: defocus, sometimes motion blur
    sig = rng.uniform(0.3, 1.2) * s
    if sig > 0.25:
        x = cv2.GaussianBlur(x, (0, 0), sig)
    if rng.random() < 0.3 * s:
        L = int(rng.integers(3, 8))
        k = np.zeros((L, L), np.float32)
        k[L // 2] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), rng.uniform(0, 180), 1), (L, L))
        x = cv2.filter2D(x, -1, k / max(k.sum(), 1e-6))
    # exposure + white balance (linear light)
    x = x * np.exp(rng.normal(0, 0.25 * s)) * np.exp(rng.normal(0, 0.06 * s, 3)).astype(np.float32)
    # vignetting
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    x = x * (1 - rng.uniform(0.05, 0.25) * s * r2 / 2)[..., None]
    # sensor noise: shot (signal-dependent) + read, a little colour noise
    full_well = rng.uniform(300, 2000) / max(s, 1e-3)
    x = rng.poisson(np.clip(x, 0, None) * full_well).astype(np.float32) / full_well
    read = rng.uniform(0.002, 0.008) * s
    x = x + rng.normal(0, read, (H, W, 1)).astype(np.float32) + rng.normal(0, read * 0.5, (H, W, 3)).astype(np.float32)
    # camera tone curve: sRGB with a soft shoulder and lifted blacks, slightly lower saturation
    y = lin_to_srgb(x / (1 + 0.15 * s * x))
    y = y * (1 - 0.04 * s) + 0.03 * s * rng.random()
    g = y.mean(2, keepdims=True)
    y = g + (y - g) * rng.uniform(0.8, 1.05)
    y = (np.clip(y, 0, 1) * 255).astype(np.uint8)
    # resolution loss + JPEG
    f = rng.uniform(0.55, 0.9) if s > 0 else 1.0
    if f < 0.98:
        y = cv2.resize(cv2.resize(y, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA), (W, H),
                       interpolation=cv2.INTER_LINEAR)
    q = int(rng.uniform(60, 90))
    ok, buf = cv2.imencode(".jpg", y[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--real", nargs="*", default=[])
    ap.add_argument("--zoom", default="", help="x0,y0,x1,y1 fractions per row ('' = no zoom row)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rd = lambda p: cv2.imread(p)[..., ::-1]  # noqa: E731
    rows = []
    for p in a.images:
        im = rd(p)
        rows.append([im, sensor_aug(im, rng), sensor_aug(im, rng)])
    W = 480
    fit = lambda im: cv2.resize(im, (W, int(im.shape[0] * W / im.shape[1])))  # noqa: E731
    reals = [fit(rd(p)) for p in a.real]
    grid = []
    for i, r in enumerate(rows):
        cells = [fit(c) for c in r] + ([reals[i]] if i < len(reals) else [np.zeros_like(fit(r[0]))] if reals else [])
        h = max(c.shape[0] for c in cells)
        grid.append(np.concatenate([np.pad(c, ((0, h - c.shape[0]), (0, 4), (0, 0)), constant_values=255) for c in cells], 1))
    w = max(g.shape[1] for g in grid)
    out = np.concatenate([np.pad(g, ((0, 4), (0, w - g.shape[1]), (0, 0)), constant_values=255) for g in grid], 0)
    cv2.imwrite(a.out, out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
