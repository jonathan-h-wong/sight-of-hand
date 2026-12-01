"""Joint flow vs the baselines, paired per frame on the C1 eval frames (CPU).

Rows: B0 (full-frame cube; GT-depth columns gt_d/<part>/*, oracle matte), C1 (oracle 3D-box crops, Pixal3D hand) and
each joint-flow rung directory (eval_joint.py rows: box crops from the deployed boxes, MANO hand). Prints, per metric,
the mean of each on the frames all of them have, and paired differences with a bootstrap 95% CI against C1 and against
the first rung (rung a), overall and by hand-occlusion bin (C1's bins).

    python cmp_joint.py --c1 'c1e/rows_*.parquet' --b0 c512/rows.parquet --rung a=rows_a --rung d=rows_d [--rung ...]
"""
import argparse
import glob

import numpy as np
import pandas as pd

OCC = ["0-10", "10-30", "30-60", ">60"]
METRICS = [("obj", "f@2"), ("obj", "f@5"), ("obj", "chamfer"), ("hand", "f@2"), ("hand", "f@5"), ("hand", "chamfer"),
           ("soup", "f@2"), ("soup", "f@5"), ("soup", "chamfer")]


def load(pattern):
    fs = sorted(glob.glob(pattern if any(c in pattern for c in "*?") else f"{pattern}/**/rows*.parquet", recursive=True))
    return pd.concat([pd.read_parquet(f) for f in fs]) if fs else None


def ci(d, rng):
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return "n/a"
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c1", required=True)
    ap.add_argument("--b0")
    ap.add_argument("--rung", action="append", default=[], help="name=path (dir or glob of rows parquet)")
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    c1 = load(a.c1)
    occ = c1.drop_duplicates("key").set_index("key").occ_bin
    cols = {}

    def series(df, part, mode, m):
        x = df[(df.part == part) & (df["mode"] == mode)].drop_duplicates("key").set_index("key")
        return x[m] if m in x else pd.Series(dtype=float)

    for part, m in METRICS:
        cols[("C1", part, m)] = series(c1, part, "cascade512", m)
    if a.b0:
        b0 = pd.read_parquet(a.b0)
        b0 = b0[(b0.get("matte", "oracle") == "oracle") & (b0.row == "b0") & (b0["mode"] == "cascade512")]
        b0 = b0.drop_duplicates("key").set_index("key")
        for part, m in METRICS:
            c = f"gt_d/{part}/{m}"
            if c in b0:
                cols[("B0", part, m)] = b0[c]
    names = []
    for r in a.rung:
        name, path = r.split("=", 1)
        names.append(name)
        df = load(path)
        for part, m in METRICS:
            mode = "mano" if part == "hand" else "cascade512"
            cols[(name, part, m)] = series(df, part, mode, m)
        for m in ("mpjpe", "pa_mpjpe"):
            cols[(name, "hand", m)] = series(df, "hand", "mano", m)
        for m in ("pen_gt_mm", "pen_gt_frac", "pen_pred_mm", "pen_pred_frac", "pen_gtgt_mm"):
            cols[(name, "soup", m)] = series(df, "soup", "cascade512", m)
        cols[(name, "obj", "ss/iou")] = series(df, "obj", "ss", "ss/iou")
    T = pd.DataFrame(cols)
    T.columns = pd.MultiIndex.from_tuples(T.columns)
    keys = T.index[T.notna().any(axis=1)]
    T = T.loc[keys]
    T["occ_bin"] = occ.reindex(T.index).values
    srcs = (["B0"] if a.b0 else []) + ["C1"] + names
    lines = []
    for part, m in METRICS + [("hand", "mpjpe"), ("hand", "pa_mpjpe"), ("soup", "pen_gt_mm"), ("soup", "pen_pred_mm"),
                              ("soup", "pen_gtgt_mm"), ("obj", "ss/iou")]:
        have = [s for s in srcs if (s, part, m) in T.columns and T[(s, part, m)].notna().any()]
        if not have:
            continue
        ok = T[[(s, part, m) for s in have]].notna().all(axis=1)
        means = "  ".join(f"{s} {T.loc[ok, (s, part, m)].mean():.3f}" for s in have)
        lines.append(f"{part:5s} {m:12s} n={ok.sum():3d}  {means}")
        for s in names:
            if (s, part, m) not in T.columns:
                continue
            for ref in [r for r in ("C1", names[0]) if r != s and (r, part, m) in T.columns]:
                d = (T.loc[ok, (s, part, m)] - T.loc[ok, (ref, part, m)]).values.astype(float)
                lines.append(f"      {s} - {ref}: {ci(d, rng)}")
    lines.append("\nby hand-occlusion bin (F@2):")
    for part in ("obj", "hand", "soup"):
        have = [s for s in srcs if (s, part, "f@2") in T.columns]
        ok = T[[(s, part, "f@2") for s in have]].notna().all(axis=1)
        g = pd.DataFrame({s: T.loc[ok, (s, part, "f@2")] for s in have}).assign(occ_bin=T.loc[ok, "occ_bin"])
        g = g.groupby("occ_bin").agg(**{s: (s, "mean") for s in have}, n=(have[0], "size")).reindex(OCC)
        lines.append(f"{part}:\n{g.round(3).to_string()}")
    if names:
        have = [s for s in names if (s, "hand", "mpjpe") in T.columns]
        g = pd.DataFrame({s: T[(s, "hand", "mpjpe")] for s in have}).assign(occ_bin=T["occ_bin"])
        lines.append("hand MPJPE (mm):\n" + g.groupby("occ_bin").mean().reindex(OCC).round(2).to_string())
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
