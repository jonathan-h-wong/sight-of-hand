"""Side-by-side gallery of prompt masks (CPU): random frames per occlusion bin, one column per method.

Each tile is a square crop around the GT amodal hand + object union (x --pad), with the predicted hand mask in orange,
the predicted object mask in blue, and the GT visible outlines in green (hand) and yellow (object). Label: method and
the two IoUs (after the big-components rule). Frames are binned by the larger of the two parts' occlusion and drawn
at random (--seed), so the sheet is representative rather than cherry-picked.

    python gallery.py --data data/ --scored compare/scored.parquet --insid3 insid3_run/s1024 --molmo m8=molmo3_8b \\
        --methods insid3_k5,m8_text --per-bin 3 --out gallery.jpg
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

from compare import BINS, LABELS, big_components

COL = {"hand": (255, 140, 0), "obj": (40, 120, 255)}
GT = {"hand": (60, 230, 90), "obj": (255, 230, 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--insid3", required=True)
    ap.add_argument("--molmo", action="append", default=[])
    ap.add_argument("--methods", default="insid3_k5,m8_text")
    ap.add_argument("--per-bin", type=int, default=3)
    ap.add_argument("--pad", type=float, default=1.6)
    ap.add_argument("--tile", type=int, default=360)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    runs = dict(s.split("=", 1) for s in a.molmo)
    methods = a.methods.split(",")

    def path(m, key, part):
        if m.startswith("insid3_k"):
            return Path(a.insid3) / "masks" / f"{key}_{part}_k{m[8:]}.png"
        lab, mode = m.split("_", 1)
        return Path(runs[lab]) / "masks" / f"{key}_{part}_{mode}.png"

    sc = pd.read_parquet(a.scored)
    sc = sc[sc.method.isin(methods)]
    occ = sc.groupby("key").occ.max()
    fb = pd.cut(occ, BINS, labels=LABELS, right=False).astype(str)
    rng = np.random.default_rng(a.seed)
    keys = []
    for b in LABELS:
        k = fb[fb == b].index.values
        keys += [(b, x) for x in rng.choice(k, min(a.per_bin, len(k)), replace=False)]
    rd = lambda p: np.asarray(Image.open(p).convert("L")) > 127  # noqa: E731
    T, H = a.tile, 22
    sheet = Image.new("RGB", (T * len(methods), (T + H) * len(keys)), "white")
    for r, (b, key) in enumerate(keys):
        img = np.asarray(Image.open(d / "queries" / f"{key}.jpg").convert("RGB"))
        am = rd(d / "queries" / f"{key}_hand_amodal.png") | rd(d / "queries" / f"{key}_obj_amodal.png")
        ys, xs = np.nonzero(am)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        s = max(xs.max() - xs.min(), ys.max() - ys.min()) * a.pad / 2
        box = (int(cx - s), int(cy - s), int(cx + s), int(cy + s))
        for c, m in enumerate(methods):
            im = img.astype(np.float32).copy()
            ious = {}
            for part in ("hand", "obj"):
                pm = big_components(rd(path(m, key, part)))
                im[pm] = im[pm] * 0.45 + np.array(COL[part]) * 0.55
                row = sc[(sc.method == m) & (sc.key == key) & (sc.part == part)]
                ious[part] = row.iou.iloc[0] if len(row) else float("nan")
            for part in ("hand", "obj"):
                g = rd(d / "queries" / f"{key}_{part}.png")
                im[g & ~ndimage.binary_erosion(g, iterations=2)] = GT[part]
            tile = Image.fromarray(im.astype(np.uint8)).crop(box).resize((T, T), Image.BILINEAR)
            y0 = r * (T + H)
            sheet.paste(tile, (c * T, y0 + H))
            dr = ImageDraw.Draw(sheet)
            dr.rectangle((c * T, y0, (c + 1) * T - 1, y0 + H - 1), fill=(0, 0, 0))
            dr.text((c * T + 6, y0 + 5), f"{m}  hand {ious['hand']:.2f}  obj {ious['obj']:.2f}  (occ {b}%)",
                    fill=(255, 255, 255))
    sheet.save(a.out, quality=88)
    print(f"{len(keys)} frames -> {a.out}")


if __name__ == "__main__":
    main()
