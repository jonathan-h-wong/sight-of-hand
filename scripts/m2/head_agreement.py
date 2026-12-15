"""Agreement of synthetic prompted heads with the real-trained head on DexYCB box-test val.

Inputs are the per-frame eval_rows parquets that train_prompted.py writes (one per head, INSID3 prompts). For each
synthetic head and part: box IoU between its box and the real head's box, the correlation of the two heads' per-frame
IoU against GT, and the deployment check (the 1.5x-padded box holds >= 95 % of the GT amodal box), split top-down
(no person in view) vs frontal.

    python head_agreement.py --real prompted_amodal_v2.parquet --synth ig1=m2ig.parquet v3=m2v3.parquet [--out d.parquet]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

TOP_DOWN = {"840412060917", "841412060263", "932122060857", "932122060861"}  # DexYCB cameras without the subject


def iou(a, b):
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    i = np.prod(np.clip(hi - lo, 0, None))
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])  # noqa: E731
    return i / (area(a) + area(b) - i)


def pad(b, f):
    c, s = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) * f / 2
    return np.r_[c - s, c + s]


def cover(b, g):
    lo, hi = np.maximum(b[:2], g[:2]), np.minimum(b[2:], g[2:])
    return np.prod(np.clip(hi - lo, 0, None)) / np.prod(g[2:] - g[:2])


def rows_of(path):
    return pd.read_parquet(path).query("prompt == 'insid3'").set_index(["key", "part"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, help="eval_rows parquet of the real-trained head")
    ap.add_argument("--synth", nargs="+", required=True, help="name=eval_rows.parquet per synthetic head")
    ap.add_argument("--gt", help="eval_rows parquet holding gt_box (default: the first --synth one)")
    ap.add_argument("--out", help="per-frame table (parquet)")
    a = ap.parse_args()
    real = rows_of(a.real)
    synth = dict(s.split("=", 1) for s in a.synth)
    gt = rows_of(a.gt or next(iter(synth.values()))).gt_box
    ok = lambda x: x is not None and len(x) == 4  # noqa: E731
    out = []
    for name, path in synth.items():
        s = rows_of(path)
        for k in s.index.intersection(real.index).intersection(gt.index):
            if not (ok(real.box[k]) and ok(s.box[k])):
                continue
            r, b, g = (np.asarray(x, float) for x in (real.box[k], s.box[k], gt[k]))
            out.append(dict(head=name, key=k[0], part=k[1], top=k[0].split("__")[2] in TOP_DOWN,
                            agree=iou(r, b), iou_real=real.iou[k], iou_syn=s.iou[k],
                            cov15_real=cover(pad(r, 1.5), g) >= 0.95, cov15_syn=cover(pad(b, 1.5), g) >= 0.95,
                            side_ratio=np.sqrt(np.prod(b[2:] - b[:2]) / np.prod(r[2:] - r[:2]))))
    d = pd.DataFrame(out)
    for (h, p), e in d.groupby(["head", "part"]):
        print(f"{h:12s} {p:4s} n {len(e)} | box IoU vs real: median {e.agree.median():.2f} mean {e.agree.mean():.2f}, "
              f"< 0.3 {(e.agree < 0.3).mean():.2f} | per-frame GT IoU r {pearsonr(e.iou_real, e.iou_syn)[0]:.2f} "
              f"rho {spearmanr(e.iou_real, e.iou_syn)[0]:.2f} | cov15 real {e.cov15_real.mean():.2f} "
              f"synth {e.cov15_syn.mean():.2f} | crop side synth/real {e.side_ratio.median():.2f}")
    print(d.groupby(["head", "top", "part"])[["agree", "cov15_real", "cov15_syn", "side_ratio"]].mean().round(3))
    if a.out:
        d.to_parquet(a.out)


if __name__ == "__main__":
    main()
