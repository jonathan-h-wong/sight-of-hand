"""INSID3 box test, analysis (CPU): box rules from the saved predicted masks, tables and an example sheet.

Box rules on the predicted mask:
  all     bounding box of every predicted pixel
  cc      bounding box of the largest connected component
  big     bounding box of the components with area >= --frac of the largest (merges an object the hand splits into
          pieces, drops small strays)
Scored against the GT modal (visible) box; 'amodal' columns against the GT amodal box.

    python analyze_box_test.py --data <prep data dir> --run <box_test out dir> --out <dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

from box_test import box_iou, box_of


def boxes(pm, frac):
    if not pm.any():
        return None, None, None
    lab, n = ndimage.label(pm)
    sz = ndimage.sum(pm, lab, range(1, n + 1))
    big = np.isin(lab, 1 + np.nonzero(sz >= frac * sz.max())[0])
    return box_of(pm), box_of(lab == 1 + int(np.argmax(sz))), box_of(big)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.2)
    a = ap.parse_args()
    d, run, out = Path(a.data), Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(run / "rows.parquet")
    rec = []
    for r in rows.itertuples():
        pm = np.asarray(Image.open(run / "masks" / f"{r.key}_{r.part}_k{r.shots}.png")) > 127
        gm = np.asarray(Image.open(d / "queries" / f"{r.key}_{r.part}.png")) > 127
        ga = np.asarray(Image.open(d / "queries" / f"{r.key}_{r.part}_amodal.png")) > 127
        gb, gab = box_of(gm), box_of(ga)
        b = dict(zip(("all", "cc", "big"), boxes(pm, a.frac)))
        rec.append({**{k: box_iou(v, gb) for k, v in b.items()}, **{f"{k}_amodal": box_iou(v, gab) for k, v in b.items()},
                    **{f"box_{k}": v for k, v in b.items()}, "gt_box": gb})
    df = pd.concat([rows.reset_index(drop=True), pd.DataFrame(rec)], axis=1)
    df.to_parquet(out / "scored.parquet")

    def summ(g):
        o = {}
        for k in ("all", "cc", "big"):
            o[f"{k} mean"] = g[k].mean()
            o[f"{k} >=0.5"] = (g[k] >= 0.5).mean()
            o[f"{k} >=0.7"] = (g[k] >= 0.7).mean()
        o["big vs amodal"] = g["big_amodal"].mean()
        o["mask IoU"] = g["mask_iou"].mean()
        o["empty"] = g["empty"].mean()
        o["n"] = len(g)
        return pd.Series(o)

    order = ["0-10", "10-30", "30-60", ">60"]
    with open(out / "summary.txt", "w") as f:
        def p(title, t):
            s = f"\n## {title}\n{t.round(3).to_string()}\n"
            print(s)
            f.write(s)
        p("overall", df.groupby(["part", "shots"]).apply(summ))
        t = df.groupby(["part", "shots", "occ_bin"]).apply(summ)[["cc mean", "big mean", "big >=0.5", "big >=0.7", "n"]]
        p("by hand-occlusion bin", t.reindex(order, level=2))
        p("hand by side", df[df.part == "hand"].groupby(["shots", "side"]).apply(summ)[["cc mean", "big mean", "big >=0.7", "n"]])
        p("object by category", df[df.part == "obj"].groupby(["grasp_obj", "shots"]).apply(summ)[["cc mean", "big mean", "big >=0.7", "n"]]
          .unstack("shots"))

    # example sheet: per part, the worst / median / best by 'big' at the largest shot count
    k = df.shots.max()
    tiles = []
    for part in ("hand", "obj"):
        g = df[(df.part == part) & (df.shots == k)].sort_values("big")
        for i in np.linspace(0, len(g) - 1, 6).round().astype(int):
            r = g.iloc[i]
            im = np.asarray(Image.open(d / "queries" / f"{r.key}.jpg").convert("RGB")).astype(np.float32)
            pm = np.asarray(Image.open(run / "masks" / f"{r.key}_{part}_k{k}.png")) > 127
            im[pm] = im[pm] * 0.5 + np.array([255, 60, 60]) * 0.5
            v = Image.fromarray(im.astype(np.uint8))
            dr = ImageDraw.Draw(v)
            if r.gt_box is not None:
                dr.rectangle(tuple(r.gt_box), outline=(0, 255, 0), width=4)
            if r.box_big is not None:
                dr.rectangle(tuple(r.box_big), outline=(255, 0, 0), width=3)
            lab = f"{'hand' if part == 'hand' else r.grasp_obj} k={k}  box IoU {r.big:.2f}  occ {r.occ_bin}"
            dr.rectangle((0, 0, 640, 26), fill=(0, 0, 0))
            dr.text((8, 7), lab, fill=(255, 255, 255))
            tiles.append(v.resize((427, 320)))
    sheet = Image.new("RGB", (427 * 6, 320 * 2))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 6) * 427, (i // 6) * 320))
    sheet.save(out / "examples.jpg", quality=88)


if __name__ == "__main__":
    main()
