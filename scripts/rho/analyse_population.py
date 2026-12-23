"""Consensus-based registration: score the population variants (population.sh outputs) on a key split.

Depth-ratio error |rho_hat / rho - 1| in percent, per set and pooled, for
  single     each seed alone (mean over seeds of the median)
  D1         the head on one shape: seed0, reenc (control), medoid, vote_t25/50/75
  mean       plain mean of mu over K seeds
  D2         precision-weighted product over K seeds
  D3         mixture peak over K seeds
  D4         product over the K^2 hand x object pairings (seeds on the diagonal)
with K = 1..Kmax (subsets averaged). Plus calibration (share of keys with |mu - y| < sigma, 68% if calibrated), seed
spread (sd of mu over seeds) vs error, and selective accuracy (median error of the most confident fraction).

    python analyse_population.py --evals DIR_WITH_eval_* --keys DIR_WITH_<name>.txt --out OUT [--shapes DIR]
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd


def err(mu, y):
    return np.abs(np.exp(mu - y) - 1) * 100


def product(mus, sds):
    w = 1 / sds ** 2
    return (w * mus).sum(1) / w.sum(1), 1 / np.sqrt(w.sum(1))


def mixture(mus, sds, n=801):
    lo, hi = (mus - 4 * sds).min(1), (mus + 4 * sds).max(1)
    g = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, n)[None]
    p = (np.exp(-0.5 * ((g[:, None] - mus[:, :, None]) / sds[:, :, None]) ** 2) / sds[:, :, None]).sum(1)
    peak = g[np.arange(len(g)), p.argmax(1)]
    m = (p * g).sum(1) / p.sum(1)
    sd = np.sqrt((p * (g - m[:, None]) ** 2).sum(1) / p.sum(1))
    return peak, sd


def stats(e):
    return {"med": float(np.median(e)), "p90": float(np.percentile(e, 90)), "u05": float((e < 0.5).mean() * 100), "n": len(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evals", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--shapes", default="")
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = Path(a.evals)
    keys = {p.stem: set(p.read_text().split()) for p in Path(a.keys).glob("*.txt")}

    def load(v):
        d = pd.read_parquet(ev / f"eval_{v}" / "val_pred.parquet")
        d = d[d.source.str.endswith("_s")].copy()
        d["set"] = d.source.str[:-2]
        d = d[[k in keys.get(s, ()) for s, k in zip(d.set, d.key)]]
        return d.set_index(["set", "key"])[["y", "mu", "log_sigma"]]

    K = a.kmax
    seeds = [load(f"seed{i}") for i in range(K)]
    idx = seeds[0].index
    for s in seeds[1:]:
        idx = idx.intersection(s.index)
    y = seeds[0].loc[idx, "y"].values
    M = np.stack([s.loc[idx, "mu"].values for s in seeds], 1)
    S = np.stack([np.exp(s.loc[idx, "log_sigma"].values) for s in seeds], 1)
    sets = idx.get_level_values(0).values
    rows = []

    def add(name, k, mu, sd=None):
        e = err(mu, y)
        for st in ["all"] + sorted(set(sets)):
            m = np.ones(len(y), bool) if st == "all" else sets == st
            r = {"method": name, "K": k, "set": st, **stats(e[m])}
            if sd is not None:
                r["cover68"] = float((np.abs(mu - y)[m] < sd[m]).mean() * 100)
            rows.append(r)
        return e

    for i in range(K):
        add(f"single_seed{i}", 1, M[:, i], S[:, i])
    for v in ["reenc", "medoid", "vote_t25", "vote_t50", "vote_t75"]:
        try:
            d = load(v).reindex(idx)
            add(f"D1_{v}", 1, d.mu.values, np.exp(d.log_sigma.values))
        except FileNotFoundError:
            pass
    for k in range(2, K + 1):
        for comb_name, f in (("mean", lambda m, s: (m.mean(1), None)), ("D2_product", product), ("D3_mixture", mixture)):
            es = [f(M[:, list(sub)], S[:, list(sub)]) for sub in itertools.combinations(range(K), k)]
            if k == K:  # one subset: full per-set rows with calibration
                add(comb_name, k, es[0][0], es[0][1])
            else:  # several subsets of size k: pooled metrics averaged over subsets
                ee = [err(m_, y) for m_, _ in es]
                rows.append({"method": comb_name, "K": k, "set": "all", "med": float(np.mean([np.median(x) for x in ee])),
                             "p90": float(np.mean([np.percentile(x, 90) for x in ee])),
                             "u05": float(np.mean([(x < 0.5).mean() * 100 for x in ee])), "n": len(y)})
    # D4: K^2 hand x object pairings
    try:
        P, Q = [], []
        for i, j in itertools.product(range(K), range(K)):
            d = seeds[i] if i == j else load(f"pair_{i}_{j}")
            d = d.reindex(idx)
            P.append(d.mu.values)
            Q.append(np.exp(d.log_sigma.values))
        P, Q = np.stack(P, 1), np.stack(Q, 1)
        mu, sd = product(P, Q)
        add("D4_pairs_product", K * K, mu, sd)
        mu, sd = mixture(P, Q)
        add("D4_pairs_mixture", K * K, mu, sd)
        add("D4_pairs_mean", K * K, P.mean(1))
    except FileNotFoundError:
        pass
    T = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "matrix.csv", index=False)
    print(T[T.set == "all"].round(3).to_string(index=False))
    print(T[T.set != "all"].pivot_table(index=["method", "K"], columns="set", values="med").round(3).to_string())

    # uncertainty: seed spread and combined sigma vs error (product over K seeds)
    mu, sd = product(M, S)
    e = err(mu, y)
    spread = M.std(1) * 100
    u = pd.DataFrame({"set": sets, "err": e, "spread": spread, "sd_prod": sd * 100, "sigma_head": S.mean(1) * 100})
    print("\nSpearman with error:", {c: round(float(u[[c, "err"]].corr("spearman").iloc[0, 1]), 3)
                                     for c in ("spread", "sd_prod", "sigma_head")})
    sel = []
    for c in ("spread", "sd_prod", "sigma_head"):
        o = np.argsort(u[c].values)
        for f in (0.25, 0.5, 0.75, 1.0):
            k = o[:max(1, int(f * len(o)))]
            sel.append({"by": c, "keep": f, "med": float(np.median(e[k])), "u05": float((e[k] < 0.5).mean() * 100)})
    sel = pd.DataFrame(sel)
    print("\nSelective accuracy (product over K seeds):")
    print(sel.pivot_table(index="by", columns="keep", values="med").round(3).to_string())
    sel.to_csv(out / "selective.csv", index=False)
    u.to_parquet(out / "uncertainty.parquet")
    if a.shapes:
        sh = pd.concat([pd.read_parquet(p) for p in Path(a.shapes).glob("*_shapes.parquet")])
        sh = sh[[k in keys.get(s, ()) for s, k in zip(sh.source, sh.key)]]
        sh["variant"] = sh.variant.where(~sh.variant.str.startswith("seed"), "seed_any")
        print("\nShape IoU vs GT (64^3, median):")
        print(sh.pivot_table(index="variant", columns="part", values="iou", aggfunc="median").round(3).to_string())


if __name__ == "__main__":
    main()
