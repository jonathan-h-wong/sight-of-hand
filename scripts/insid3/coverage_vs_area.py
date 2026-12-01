"""Coverage of the GT amodal box vs box size, per method and hand-occlusion bin (CPU).

A fair comparison of padded INSID3 boxes against learned amodal boxes: padding raises coverage by making the box
bigger, so each method's box is padded by f in --pads, and for every f we record the share of frames whose padded box
covers >= 95% of the GT amodal box and the median padded-box area relative to the GT amodal box. Methods are then
compared at matched area: coverage interpolated at area ratios --at.

Methods: 'insid3' (INSID3 mask box, largest-components rule) and each prompted-head eval in --evals
(train_prompted.py eval_rows_*.parquet; INSID3 prompts; box rule at threshold 0.5 and 0.3).

    python coverage_vs_area.py --data <prep_box_test data> --insid3-masks <box_test out>/masks \\
        --evals v1=.../eval_rows_4000.parquet v2=.../eval_rows_N.parquet --out cov_area.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from amodal_from_insid3 import big_components, cover, pad_box
from box_test import box_of

OCC = ["0-10", "10-30", "30-60", ">60"]


def area(b):
    return 0.0 if b is None else (b[2] - b[0]) * (b[3] - b[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--insid3-masks", required=True)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--evals", nargs="*", default=[])
    ap.add_argument("--pads", default="1.0,1.1,1.2,1.3,1.5,1.75,2.0,2.5")
    ap.add_argument("--at", default="1.5,2.0,3.0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, im = Path(a.data), Path(a.insid3_masks)
    pads = [float(x) for x in a.pads.split(",")]
    qs = pd.read_parquet(d / "queries.parquet").set_index("key")
    rd = lambda p: np.asarray(Image.open(p)) > 127  # noqa: E731
    boxes = []  # (method, key, part, box, gt)
    gt = {}
    for k in qs.index:
        for p in ("hand", "obj"):
            g = box_of(rd(d / "queries" / f"{k}_{p}_amodal.png"))
            if g is None:
                continue
            gt[(k, p)] = g
            boxes.append(("insid3", k, p, box_of(big_components(rd(im / f"{k}_{p}_k{a.shots}.png"))), g))
    for spec in a.evals:
        name, path = spec.split("=", 1)
        ev = pd.read_parquet(path)
        ev = ev[ev.prompt == "insid3"]
        for col, sfx in (("box", ""), ("box_t03", "_t03")):
            if col in ev:
                for r in ev.itertuples():
                    b = getattr(r, col)
                    boxes.append((f"{name}{sfx}", r.key, r.part, None if b is None else tuple(b), gt[(r.key, r.part)]))
    rows = []
    for m, k, p, b, g in boxes:
        for f in pads:
            pb = pad_box(b, f)
            rows.append({"method": m, "key": k, "part": p, "occ_bin": qs.at[k, "occ_bin"], "pad": f,
                         "cov": cover(pb, g) >= 0.95, "area_ratio": area(pb) / area(g)})
    df = pd.DataFrame(rows)
    curve = df.groupby(["part", "occ_bin", "method", "pad"]).agg(cov=("cov", "mean"), area=("area_ratio", "median")).reset_index()
    curve.to_csv(a.out, index=False)
    # coverage at matched median area ratio (linear interpolation along each method's padding curve)
    at = [float(x) for x in a.at.split(",")]
    out = []
    for (part, b, m), g in curve.groupby(["part", "occ_bin", "method"]):
        g = g.sort_values("area")
        out.append({"part": part, "occ_bin": b, "method": m,
                    **{f"cov@area{x:g}": float(np.interp(x, g["area"], g["cov"])) if g["area"].min() <= x else np.nan
                       for x in at}})
    t = pd.DataFrame(out).set_index(["part", "occ_bin", "method"]).round(3)
    t = t.reindex([(p, b, m) for p in ("hand", "obj") for b in OCC for m in sorted(df.method.unique())
                   if (p, b, m) in t.index])
    print(t.to_string())
    t.to_csv(Path(a.out).with_name(Path(a.out).stem + "_matched.csv"))


if __name__ == "__main__":
    main()
