"""Fine padding sweep on prompted-head boxes (CPU): box IoU and coverage of the GT amodal box per padding factor.

Padding only lowers box IoU (it peaks unpadded); the useful question is the smallest pad that saturates coverage.
Per threshold (box = 0.5, box_t03 = 0.3) and part: mean box IoU, mean covered fraction of the GT amodal box, share of
frames covered >= 95% / >= 99%, and >= 95% coverage by hand-occlusion bin. INSID3 prompts only.

    python pad_sweep.py --data <prep_box_test data> --evals .../eval_rows_4000.parquet --out pad_sweep.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from amodal_from_insid3 import cover, pad_box
from box_test import box_iou, box_of

OCC = ["0-10", "10-30", "30-60", ">60"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--evals", required=True)
    ap.add_argument("--pads", default="1.0,1.05,1.1,1.15,1.2,1.25,1.3,1.4,1.5,1.6,1.75,2.0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    pads = [float(x) for x in a.pads.split(",")]
    e = pd.read_parquet(a.evals)
    e = e[e.prompt == "insid3"]
    gt = {(r.key, r.part): box_of(np.asarray(Image.open(d / "queries" / f"{r.key}_{r.part}_amodal.png")) > 127)
          for r in e.itertuples()}
    rows = []
    for col in ("box", "box_t03"):
        for r in e.itertuples():
            b = getattr(r, col)
            b = None if b is None else tuple(b)
            g = gt[(r.key, r.part)]
            for f in pads:
                pb = pad_box(b, f)
                c = cover(pb, g)
                rows.append({"th": col, "part": r.part, "bin": r.occ_bin, "pad": f, "iou": box_iou(pb, g),
                             "cov": c, "cov95": c >= 0.95, "cov99": c >= 0.99})
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    for th in ("box", "box_t03"):
        for p in ("hand", "obj"):
            x = df[(df.th == th) & (df.part == p)]
            t = x.groupby("pad")[["iou", "cov", "cov95", "cov99"]].mean()
            t = t.join(x.groupby(["pad", "bin"]).cov95.mean().unstack()[OCC].add_prefix("cov95 "))
            print(th, p)
            print(t.round(3).to_string())


if __name__ == "__main__":
    main()
