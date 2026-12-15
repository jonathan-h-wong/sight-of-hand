#!/usr/bin/env python3
"""Match synthetic frames to a real camera's image statistics (domain-gap probe 3; eval only).

fit    per real frame: CIELAB mean and std per channel, sensor-noise sigma (Immerkaer's estimator on grey), and
       sharpness (mean |Laplacian| of the 2x-downsampled grey, which noise barely touches). DexYCB: fit on the
       box-test REFERENCE frames (train split), not the val queries the probes score.
apply  per synthetic frame, the statistics of one random real frame: LAB mean / std transfer, Gaussian blur to the
       target sharpness, Gaussian noise up to the target sigma, JPEG at 75-92. Every *.jpg under --src is mapped to
       the same path under --dst; every other file is copied as is.

    python camera_match.py fit --real bt/refs --out dexycb_cam.parquet
    python camera_match.py apply --stats dexycb_cam.parquet --src pa --dst pa_cam
"""
import argparse
import shutil
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(g):
    """Immerkaer (1996), grey in 0-255."""
    h, w = g.shape
    return float(np.sqrt(np.pi / 2) * np.abs(cv2.filter2D(g, -1, M))[1:-1, 1:-1].sum() / (6 * (w - 2) * (h - 2)))


def sharp(g):
    s = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return float(np.abs(cv2.Laplacian(s, cv2.CV_32F)).mean())


def stats(img_bgr):
    lab = cv2.cvtColor(img_bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return {**{f"mu{i}": float(lab[:, i].mean()) for i in range(3)}, **{f"sd{i}": float(lab[:, i].std()) for i in range(3)},
            "noise": noise_sigma(g), "sharp": sharp(g)}


def fit(a):
    rows = [stats(cv2.imread(str(p))) for p in sorted(Path(a.real).rglob("*.jpg"))]
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    print(f"{len(df)} real frames\n{df.describe().round(3).to_string()}")


def transform(img, t, rng):
    x = img.astype(np.float32) / 255
    lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
    for i in range(3):
        c = lab[..., i]
        lab[..., i] = (c - c.mean()) / max(c.std(), 1e-3) * t[f"sd{i}"] + t[f"mu{i}"]
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    x = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255
    g = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_BGR2GRAY)
    best, bs = x, abs(sharp(g) - t["sharp"])
    for s in (0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0):  # blur until the sharpness is closest to the target
        y = cv2.GaussianBlur(x, (0, 0), s)
        d = abs(sharp(cv2.cvtColor(y, cv2.COLOR_BGR2GRAY)) - t["sharp"])
        if d < bs:
            best, bs = y, d
    x = best
    cur = noise_sigma(cv2.cvtColor(x.astype(np.float32), cv2.COLOR_BGR2GRAY))
    add = np.sqrt(max(t["noise"] ** 2 - cur ** 2, 0.0))
    x = x + rng.normal(0, add, x.shape[:2])[..., None] * 0.6 + rng.normal(0, add * 0.8, x.shape)  # luma + chroma
    return np.clip(x, 0, 255).astype(np.uint8)


def _one(job):
    src, dst, st_path = job
    st = pd.read_parquet(st_path)
    rng = np.random.default_rng(zlib.crc32(str(src).encode()))
    t = st.iloc[int(rng.integers(len(st)))]
    out = transform(cv2.imread(str(src)), t, rng)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 93))])


def apply(a):
    src, dst = Path(a.src), Path(a.dst)
    jobs = []
    for p in src.rglob("*"):
        q = dst / p.relative_to(src)
        if p.is_dir():
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".jpg":
            jobs.append((p, q, a.stats))
        else:
            shutil.copy(p, q)
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(_one, jobs, chunksize=16))
    print(f"camera-matched {len(jobs)} frames -> {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--real", required=True)
    f.add_argument("--out", required=True)
    p = sp.add_parser("apply")
    p.add_argument("--stats", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    fit(a) if a.cmd == "fit" else apply(a)


if __name__ == "__main__":
    main()
