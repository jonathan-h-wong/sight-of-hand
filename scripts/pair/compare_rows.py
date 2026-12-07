"""Paired comparison of eval_pair.py rows (cascade512): B - A per frame, means with sequence-clustered bootstrap CIs.

Usage: compare_rows.py --rows DIR_OR_GLOB... --a pair_v1c --b pair_ds1 [--b pair_ds1x]
Metrics: per part (hand, obj): f@2, chamfer, contact/f@2, contact/err_mm; soup: f@2, contact/f@2, pen_pred_mm.
"""
import argparse
import glob

import numpy as np
import pandas as pd

MET = {"hand": ["f@2", "chamfer", "contact/f@2", "contact/err_mm"], "obj": ["f@2", "chamfer", "contact/f@2", "contact/err_mm"],
       "soup": ["f@2", "contact/f@2", "pen_pred_mm"]}


def boot(diff, groups, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(diff).groupby(np.asarray(groups))
    s, c = g.sum().values, g.count().values
    idx = rng.integers(0, len(s), (n, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", action="append", required=True)
    a = ap.parse_args()
    fs = [f for p in a.rows for f in glob.glob(p, recursive=True)]
    d = pd.concat([pd.read_parquet(f) for f in fs])
    d = d[d["mode"] == "cascade512"].drop_duplicates(["row", "key", "part"])
    out = []
    for b in a.b:
        for part, mets in MET.items():
            x = d[d.part == part].pivot(index="key", columns="row")
            for m in mets:
                if m not in d:
                    continue
                v = x[m][[a.a, b]].dropna()
                diff = (v[b] - v[a.a]).values
                lo, hi = boot(diff, [k.split("__")[1] for k in v.index])
                out.append({"b": b, "part": part, "metric": m, "n": len(v), a.a: v[a.a].mean(), "B": v[b].mean(),
                            "diff": diff.mean(), "ci_lo": lo, "ci_hi": hi})
    r = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
