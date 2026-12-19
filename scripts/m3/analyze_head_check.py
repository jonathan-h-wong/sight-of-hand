"""Frozen prompted amodal head (v2) on M3 datasets vs DexYCB: deployed-box quality and error, per dataset.

    python scripts/m3/analyze_head_check.py --rows eval_rows.pkl --queries queries.parquet --insid3 rows.parquet \\
        --dexycb-rows eval_rows_4000.parquet --jitter jitter.json --out report.md

Deployed rule: INSID3 5-shot masks -> head -> box at probability 0.3 (box_t03). Box IoU vs the GT amodal box, coverage
(box padded 1.2x covers >= 95% of the GT box), empty rate; per hand-occlusion bin. Error in the jitter format training
boxes are drawn from (centre offset in GT box sides, log side ratio): robust spread (1.4826 MAD, outlier-insensitive) and
the far-miss rate (|offset| > 0.5 box), next to the DexYCB numbers in jitter.json that M3 training boxes use now.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OCC = ["0-10", "10-30", "30-60", ">60"]


def err_stats(dx, dy, ls):
    dx, dy, ls = (np.asarray(v, np.float64) for v in (dx, dy, ls))
    rmad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
    c = np.r_[dx, dy]
    return {"n": len(dx), "centre_rsd": rmad(c), "centre_sd": float(np.sqrt(np.mean(c ** 2))),
            "logscale_rsd": rmad(ls), "logscale_med": float(np.median(ls)),
            "far_miss": float(np.mean(np.maximum(np.abs(dx), np.abs(dy)) > 0.5))}


def errors(d):
    g = np.stack([np.asarray(b, np.float64) for b in d.gt_box])
    p = np.stack([np.asarray(b, np.float64) for b in d.box_t03])
    gw, gh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]
    dx = ((p[:, 0] + p[:, 2]) - (g[:, 0] + g[:, 2])) / 2 / gw
    dy = ((p[:, 1] + p[:, 3]) - (g[:, 1] + g[:, 3])) / 2 / gh
    ls = 0.5 * (np.log((p[:, 2] - p[:, 0]) / gw) + np.log((p[:, 3] - p[:, 1]) / gh))
    return dx, dy, ls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--insid3", help="box_test rows.parquet (INSID3 mask quality and empties)")
    ap.add_argument("--dexycb-rows", help="prompted_amodal_v2 eval_rows on the DexYCB box-test val")
    ap.add_argument("--jitter", help="work/joint/jitter.json (DexYCB deployed-box error)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q = pd.read_parquet(a.queries)[["key", "dataset_set"]]
    df = pd.read_pickle(a.rows)
    df = df[df.prompt == "insid3"].merge(q, on="key")
    if a.dexycb_rows:
        dx_ = pd.read_parquet(a.dexycb_rows)
        dx_ = dx_[dx_.prompt == "insid3"].assign(dataset_set="dexycb (v2 val)")
        df = pd.concat([dx_, df], ignore_index=True)
    order = [s for s in ["dexycb (v2 val)", "ho3d", "hoi4d", "arctic", "e2"] if s in set(df.dataset_set)]
    L = ["# Frozen prompted amodal head (v2) on the M3 datasets\n",
         "Deployed boxes: INSID3 5-shot -> head -> box at p=0.3. IoU vs GT amodal box; cov12 = 1.2x-padded box covers "
         ">=95% of the GT box.\n"]
    m = df.groupby(["dataset_set", "part"])[["iou_t03", "cov12_t03", "cov15_t03", "empty_t03", "ins_iou"]].mean()
    m["n"] = df.groupby(["dataset_set", "part"]).size()
    m = m.reindex([(s, p) for s in order for p in ("hand", "obj") if (s, p) in m.index]).round(3)
    L += ["## Overall (ins_iou = INSID3 mask's own box vs the amodal box)\n", m.to_markdown(), ""]
    b = df.groupby(["dataset_set", "part", "occ_bin"]).iou_t03.mean().unstack("occ_bin")
    b = b.reindex(columns=[o for o in OCC if o in b.columns])
    b = b.reindex([(s, p) for s in order for p in ("hand", "obj") if (s, p) in b.index]).round(3)
    n = df.groupby(["dataset_set", "part", "occ_bin"]).size().unstack("occ_bin").reindex(index=b.index, columns=b.columns)
    L += ["## Box IoU (p=0.3) by hand-occlusion bin\n", b.to_markdown(), "", "frames per cell:\n", n.to_markdown(), ""]
    rows = []
    if a.jitter:
        j = json.load(open(a.jitter))
        for p in ("hand", "obj"):
            rows.append({"set": "dexycb (jitter.json, used for M3 training boxes)", "part": p,
                         **err_stats(j[p]["dx"], j[p]["dy"], j[p]["logscale"])})
    for s in order:
        if s.startswith("dexycb"):
            continue
        for p in ("hand", "obj"):
            d = df[(df.dataset_set == s) & (df.part == p) & ~df.empty_t03.astype(bool)]
            if len(d):
                rows.append({"set": s, "part": p, **err_stats(*errors(d))})
    e = pd.DataFrame(rows).set_index(["set", "part"]).round(3)
    L += ["## Box error in the training-jitter format (non-empty boxes)\n", e.to_markdown(), ""]
    if a.insid3:
        r = pd.read_parquet(a.insid3)
        r = r[r.shots == r.shots.max()]
        s = r.groupby(["dataset", "part"])[["box_iou_cc", "box_iou_cc_amodal", "mask_iou", "empty", "seconds"]].mean()
        L += ["## INSID3 alone (modal box IoU of the largest component, modal mask IoU)\n", s.round(3).to_markdown(), ""]
    Path(a.out).write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
