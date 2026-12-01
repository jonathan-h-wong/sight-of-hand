"""C1 + decoded-occupancy stage 1 (c1occ) vs C1, paired per frame on the 390 val frames (eval_crop.sh rows).
argv: dir holding c1e/rows_*.parquet (C1) and c1occ/rows_*.parquet; prints paired diffs (bootstrap 95% CI) and by-bin means."""
import glob
import sys

import numpy as np
import pandas as pd

S = sys.argv[1]
c1 = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{S}/c1e/rows_*.parquet")])
rows = {"c1": c1}
for src in ("occ",):
    fs = glob.glob(f"{S}/c1occ/rows_*.parquet")
    if fs:
        rows[src] = pd.concat([pd.read_parquet(f) for f in fs])
rng = np.random.default_rng(0)


def ci(d):
    d = d[~np.isnan(d)]
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def get(df, part, mode, m):
    return df[(df.part == part) & (df["mode"] == mode)].drop_duplicates("key").set_index("key")[m]


spec = [("hand", "ss", "ss/iou"), ("obj", "ss", "ss/iou"), ("hand", "ss", "ss/recall"), ("obj", "ss", "ss/recall"),
        ("hand", "ss", "ss/precision"), ("obj", "ss", "ss/precision"),
        ("soup", "ss", "b0grid/iou"), ("hand", "cascade512", "f@2"), ("obj", "cascade512", "f@2"),
        ("soup", "cascade512", "f@2"), ("hand", "cascade512", "f@5"), ("soup", "cascade512", "chamfer")]
for src in [s for s in ("occ",) if s in rows]:
    r = rows[src]
    print(f"\n=== c1occ vs C1 (frames {r.key.nunique()}, errors {int(r['error'].notna().sum()) if 'error' in r else 0})")
    for part, mode, m in spec:
        a, b = get(r, part, mode, m), get(c1, part, mode, m)
        b = b.reindex(a.index)
        ok = a.notna() & b.notna()
        print(f"{part:5s} {mode:11s} {m:14s} occ {a[ok].mean():.3f}  C1 {b[ok].mean():.3f}  diff {ci((a[ok] - b[ok]).values)}  n={ok.sum()}")
order = ["0-10", "10-30", "30-60", ">60"]
for part, mode, m in (("hand", "ss", "ss/iou"), ("obj", "ss", "ss/iou"), ("soup", "ss", "b0grid/iou"),
                      ("hand", "cascade512", "f@2"), ("obj", "cascade512", "f@2"), ("soup", "cascade512", "f@2")):
    base = c1[(c1.part == part) & (c1["mode"] == mode)].drop_duplicates("key").set_index("key")
    t = pd.DataFrame({"occ_bin": base.occ_bin, "C1": base[m]})
    for src in [s for s in ("occ",) if s in rows]:
        t[src] = get(rows[src], part, mode, m).reindex(t.index)
    t = t.dropna()
    g = t.groupby("occ_bin").agg(**{k: (k, "mean") for k in t.columns if k != "occ_bin"}, n=("C1", "size"))
    print(f"\n{part} {mode} {m} by hand-occlusion bin:")
    print(g.reindex([o for o in order if o in g.index]).round(3).to_string())
