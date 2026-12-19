"""Zero-shot prompt-mask comparison, INSID3 vs Molmo3 (CPU): IoU by occlusion bin and the share of total misses.

Scores every method's saved masks on the INSID3 box-test queries (prep_box_test.py data: 727 DexYCB s0 val frames)
the same way:
  INSID3   box_test.py masks, <run>/masks/<key>_<part>_k<k>.png (k = 1, 5; 5-shot at 1024 px is the deployed setting)
  Molmo3   molmo3_seg.py masks, <run>/masks/<key>_<part>_<mode>.png

Per (method, query, part), on the raw mask and on the 'big components' mask (components >= 20% of the largest, the
rule the prompted head's prompts use):
  iou         mask IoU vs the GT modal (visible) mask -- the primary number, the prompt is a visible-mask prompt
  miss        iou < --miss (0.3): the prompt is effectively wrong or empty
  box_iou     bounding box IoU vs the GT modal box
  amodal_iou  mask IoU vs the GT amodal mask (for reference; neither model is asked for the hidden part)
Grasp phase from the box-test index (approach / contact) gets its own table: a class-agnostic "held" prompt rightly
returns nothing before contact.
Occlusion per part: hand 1 - hand_visible_frac, object 1 - obj_visible_frac (hidden by the hand and anything else),
binned 0-10 / 10-30 / 30-60 / >60 %.

Paired differences vs the reference method (--ref, default insid3_k5) with sequence-clustered bootstrap 95% CIs.
Writes <out>/scored.parquet, summary.md, occlusion.png and examples_<part>.jpg.

    python compare.py --data data/ --insid3 insid3_run/s1024 --molmo m8=molmo_8b [--molmo m4=molmo_4b] --out out/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

BINS, LABELS = [0, 0.1, 0.3, 0.6, 1.01], ["0-10", "10-30", "30-60", ">60"]


def box_of(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def big_components(m, frac=0.2):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sz = ndimage.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sz >= frac * sz.max())[0])


def iou(p, g):
    u = (p | g).sum()
    return float((p & g).sum() / u) if u else 1.0


def boot(x, groups, n=4000, seed=0):
    """95% CI of the mean of x, resampling sequences (frames of a sequence are not independent)."""
    rng = np.random.default_rng(seed)
    g = pd.Series(np.asarray(x, float)).groupby(np.asarray(groups))
    s, c = g.sum().values, g.count().values
    if len(s) < 2:
        return np.nan, np.nan
    i = rng.integers(0, len(s), (n, len(s)))
    m = s[i].sum(1) / c[i].sum(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--insid3", help="box_test.py output dir (masks/)")
    ap.add_argument("--insid3-shots", default="1,5")
    ap.add_argument("--molmo", action="append", default=[], help="LABEL=DIR of a molmo3_seg.py run, repeatable")
    ap.add_argument("--fallback", action="append", default=[],
                    help="NAME=A,B: method A's mask, or B's where A's is empty (e.g. m8_text_or_ins=m8_text,insid3_k5)")
    ap.add_argument("--ref", default="insid3_k5")
    ap.add_argument("--plot", help="comma list of methods to draw (default: all)")
    ap.add_argument("--miss", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = pd.read_parquet(d / "queries.parquet")
    meth = {}  # method -> (part -> mask path fn)
    if a.insid3:
        for k in a.insid3_shots.split(","):
            meth[f"insid3_k{k}"] = lambda key, part, k=k: Path(a.insid3) / "masks" / f"{key}_{part}_k{k}.png"
    for spec in a.molmo:
        lab, run = spec.split("=", 1)
        modes = sorted({p.stem.rsplit("_", 1)[1] for p in (Path(run) / "masks").glob("*.png")})
        for mode in modes:
            meth[f"{lab}_{mode}"] = lambda key, part, run=run, mode=mode: Path(run) / "masks" / f"{key}_{part}_{mode}.png"
    rd = lambda p: np.asarray(Image.open(p).convert("L")) > 127  # noqa: E731
    rec = []
    for q in qs.itertuples():
        for part in ("hand", "obj"):
            gm, ga = rd(d / "queries" / f"{q.key}_{part}.png"), rd(d / "queries" / f"{q.key}_{part}_amodal.png")
            gb = box_of(gm)
            occ = q.hand_hidden if part == "hand" else 1 - q.obj_visible_frac
            for m, fn in meth.items():
                p = fn(q.key, part)
                if not p.exists():
                    continue
                raw = rd(p)
                if raw.shape != gm.shape:
                    raw = np.asarray(Image.fromarray(raw).resize(gm.shape[::-1], Image.NEAREST))
                big = big_components(raw)
                rec.append({"method": m, "key": q.key, "seq": q.seq, "part": part, "grasp_obj": q.grasp_obj,
                            "phase": q.kind,
                            "occ": occ, "gt_px": int(gm.sum()), "empty": not raw.any(),
                            "iou_raw": iou(raw, gm), "iou": iou(big, gm), "amodal_iou": iou(big, ga),
                            "box_iou": box_iou(box_of(big), gb)})
    df = pd.DataFrame(rec)
    for spec in a.fallback:
        nm, ab = spec.split("=", 1)
        ma, mb = ab.split(",")
        x, y = df[df.method == ma].set_index(["part", "key"]), df[df.method == mb].set_index(["part", "key"])
        y = y.loc[y.index.intersection(x.index)]
        x = x.loc[y.index]
        z = x.copy()
        z.loc[x["empty"].values] = y.loc[x["empty"].values]
        df = pd.concat([df, z.assign(method=nm).reset_index()])
        meth[nm] = lambda key, part, ma=ma, mb=mb, x=x: meth[mb if x.loc[(part, key), "empty"] else ma](key, part)
    df["occ_bin"] = pd.Categorical(pd.cut(df.occ, BINS, labels=LABELS, right=False).astype(str), LABELS, ordered=True)
    df["miss"] = df.iou < a.miss
    df["miss_raw"] = df.iou_raw < a.miss
    # compare on the frames every method has (a partial Molmo run must not be scored on an easier subset)
    # (per part: 'held' is an object-only mode)
    n_meth = df.groupby(["part", "key"]).method.nunique()
    n_part = df.groupby("part").method.nunique()
    full = n_meth[n_meth.values == n_part.loc[n_meth.index.get_level_values(0)].values].index
    df = df.set_index(["part", "key"]).loc[full].reset_index()
    df.to_parquet(out / "scored.parquet")
    order = [m for m in meth if m in set(df.method)]

    lines = ["# Zero-shot prompt masks: INSID3 vs Molmo3\n",
             f"{df.key.nunique()} DexYCB s0 val frames ({df.seq.nunique()} sequences); IoU vs the GT visible mask after "
             f"the big-components rule; miss = IoU < {a.miss}. CIs: 95%, sequence-clustered bootstrap.\n"]

    def table(title, t, fmt="{:.3f}"):
        lines.append(f"\n## {title}\n")
        lines.append(t.to_markdown(floatfmt=".3f") if fmt else t.to_markdown())
        lines.append("")

    for part in ("hand", "obj"):
        g = df[df.part == part]
        order = [m for m in meth if m in set(g.method)]
        o = g.groupby("method").agg(iou=("iou", "mean"), iou_raw=("iou_raw", "mean"), miss=("miss", "mean"),
                                    miss_raw=("miss_raw", "mean"), empty=("empty", "mean"), box_iou=("box_iou", "mean"),
                                    amodal_iou=("amodal_iou", "mean"), n=("iou", "size")).reindex(order)
        table(f"{part}: overall", o)
        t = g.pivot_table(index="method", columns="phase", values=["iou", "miss", "empty"], aggfunc="mean").reindex(order)
        t.columns = [f"{p} {m}" for m, p in t.columns]
        table(f"{part}: by grasp phase (approach: before contact, nothing held yet; contact: in hand)",
              t[sorted(t.columns)])
        n = g[g.method == order[0]].groupby("occ_bin", observed=False).size().rename("n")
        t = g.pivot_table(index="method", columns="occ_bin", values="iou", aggfunc="mean", observed=False).reindex(order)
        table(f"{part}: mean IoU by occlusion bin (n per bin: {', '.join(f'{k} {v}' for k, v in n.items())})", t)
        t = g.pivot_table(index="method", columns="occ_bin", values="miss", aggfunc="mean", observed=False).reindex(order)
        table(f"{part}: miss rate (IoU < {a.miss}) by occlusion bin", t)
        if a.ref in order:
            ref = g[g.method == a.ref].set_index("key")
            rows = []
            for m in order:
                if m == a.ref:
                    continue
                x = g[g.method == m].set_index("key").loc[ref.index]
                for b in ["all"] + LABELS:
                    sel = np.ones(len(ref), bool) if b == "all" else (ref.occ_bin == b).values
                    if sel.sum() == 0:
                        continue
                    r = {"method": m, "bin": b, "n": int(sel.sum())}
                    for met in ("iou", "miss"):
                        dlt = x[met].values[sel].astype(float) - ref[met].values[sel].astype(float)
                        lo, hi = boot(dlt, ref.seq.values[sel])
                        r[f"{met} delta"], r[f"{met} CI"] = dlt.mean(), f"[{lo:+.3f}, {hi:+.3f}]"
                    rows.append(r)
            table(f"{part}: paired difference vs {a.ref} (method - ref)", pd.DataFrame(rows).set_index(["method", "bin"]))
    order = [m for m in meth if m in set(df.method)]
    if df.grasp_obj.nunique() > 1:
        t = df[df.part == "obj"].pivot_table(index="grasp_obj", columns="method", values="iou", aggfunc="mean")[order]
        table("obj: mean IoU by category", t)
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    plot(df, a.plot.split(",") if a.plot else order, a.miss, out / "occlusion.png")
    examples(df, d, meth, a.ref, out)


def plot(df, order, thr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pal = ["#4a6fa5", "#9db4d6", "#c2185b", "#e57399", "#f2a541", "#6aa84f", "#7e57c2", "#8d6e63"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), sharex="col")
    for j, part in enumerate(("hand", "obj")):
        g = df[df.part == part]
        n = g[g.method == order[0]].groupby("occ_bin", observed=False).size()
        for i, (met, lab) in enumerate((("iou", "mean IoU (visible mask)"), ("miss", f"miss rate (IoU < {thr})"))):
            for c, m in zip(pal, order):
                if m not in set(g.method):
                    continue
                y = g[g.method == m].groupby("occ_bin", observed=False)[met].mean()
                ls = "--" if m.startswith("insid3") else "-"
                ax[i, j].plot(range(len(LABELS)), y.values, ls, marker="o", color=c, label=m, lw=2)
            ax[i, j].set_ylabel(lab)
            ax[i, j].grid(alpha=0.3)
            ax[i, j].spines[["top", "right"]].set_visible(False)
        ax[0, j].set_title({"hand": "hand", "obj": "grasped object"}[part])
        ax[1, j].set_xticks(range(len(LABELS)), [f"{b}%\nn={n[b]}" for b in LABELS])
        ax[1, j].set_xlabel("occlusion (hidden share of the amodal mask)")
    ax[0, 1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def examples(df, d, meth, ref, out, n=6):
    """Per part: the frames where the best Molmo3 mode and the reference differ most, both ways."""
    for part in ("hand", "obj"):
        g = df[df.part == part]
        mol = [m for m in set(g.method) if not m.startswith("insid3")]
        if ref not in set(g.method) or not mol:
            continue
        best = g[g.method.isin(mol)].groupby("method").iou.mean().idxmax()
        x = g[g.method == best].set_index("key").iou - g[g.method == ref].set_index("key").iou
        keys = list(x.nsmallest(n // 2).index) + list(x.nlargest(n // 2).index)
        tiles = []
        for key in keys:
            img = np.asarray(Image.open(d / "queries" / f"{key}.jpg").convert("RGB"))
            gm = np.asarray(Image.open(d / "queries" / f"{key}_{part}.png")) > 127
            row = []
            for m in (ref, best):
                pm = big_components(np.asarray(Image.open(meth[m](key, part)).convert("L")) > 127)
                im = img.astype(np.float32).copy()
                im[pm] = im[pm] * 0.45 + np.array([230, 50, 90]) * 0.55
                edge = gm & ~ndimage.binary_erosion(gm, iterations=2)
                im[edge] = (60, 230, 90)
                v = Image.fromarray(im.astype(np.uint8))
                dr = ImageDraw.Draw(v)
                r = g[(g.method == m) & (g.key == key)].iloc[0]
                dr.rectangle((0, 0, 640, 24), fill=(0, 0, 0))
                dr.text((8, 6), f"{m}  IoU {r.iou:.2f}  occ {r.occ:.0%}", fill=(255, 255, 255))
                row.append(v.resize((427, 320)))
            tiles.append(row)
        sheet = Image.new("RGB", (427 * 2, 320 * len(tiles)), "white")
        for i, row in enumerate(tiles):
            for j, t in enumerate(row):
                sheet.paste(t, (j * 427, i * 320))
        sheet.save(out / f"examples_{part}.jpg", quality=85)


if __name__ == "__main__":
    main()
