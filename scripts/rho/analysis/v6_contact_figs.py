"""Metrics and figures from v6_contact_eval.py output. Usage: python -I v6_contact_figs.py IN.npz OUTDIR"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

z = np.load(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
thr = float(z["thr"]); lab = z["lab"].astype(np.float32); val = z["val"]
N, P2 = lab.shape; n = P2 // 2
tru = lab < thr
EST = {"posterior": z["post"].astype(np.float32), "predicted gap": z["pred"].astype(np.float32),
       "sweep depth only": z["swp"].astype(np.float32)}


def auroc(s, t):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r); r = (sums / cnt)[inv]
    npos = t.sum(); nneg = len(t) - npos
    return float((r[t].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def f1(p, t):
    tp = (p & t).sum(); return float(2 * tp / max(2 * tp + (p & ~t).sum() + (~p & t).sum(), 1))


hand = np.zeros_like(val); hand[:, :n] = True
derr = np.abs(np.exp(z["mu_s"].astype(np.float64) - z["y"]) - 1) * 100
derr6 = np.abs(np.exp(z["mu"].astype(np.float64) - z["y"]) - 1) * 100
minlab = np.where(val[:, :n], lab[:, :n], 1e3).min(1)
touch, hover = minlab < 0.5, minlab > 2.0
M = {"frames": int(N), "touch_frames": int(touch.sum()), "hover_frames": int(hover.sum()),
     "positive_rate_hand": float(tru[val & hand].mean()), "positive_rate_obj": float(tru[val & ~hand].mean()),
     "depth_err_med_sweep": float(np.median(derr)), "depth_err_med_v6": float(np.median(derr6))}
for nm, s in EST.items():
    for part, mk in (("hand", val & hand), ("obj", val & ~hand)):
        M[f"{nm}/{part}_auroc"] = auroc(s[mk], tru[mk]); M[f"{nm}/{part}_f1"] = f1(s[mk] > 0.5, tru[mk])
    sc = np.where(val[:, :n], s[:, :n], 0).max(1)
    sel = touch | hover
    M[f"{nm}/touch_auroc"] = auroc(sc[sel], touch[sel])
    for lo, hi in ((0, 1), (1, 3), (3, 100)):
        fr = (derr >= lo) & (derr < hi); mk = val & hand & fr[:, None]
        M[f"{nm}/hand_f1_deptherr_{lo}-{hi}"] = f1(s[mk] > 0.5, tru[mk])
for lo, hi in ((0, 1), (1, 3), (3, 100)):
    M[f"frames_deptherr_{lo}-{hi}"] = int(((derr >= lo) & (derr < hi)).sum())
json.dump(M, open(out / "metrics.json", "w"), indent=1)
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in M.items()}, indent=0))

# ---- figures
cm = LinearSegmentedColormap.from_list("c", [(0.80, 0.80, 0.80), (0.93, 0.55, 0.45), (0.62, 0.05, 0.05)])
fr_f1 = np.array([f1(z["post"][i][val[i]] > 0.5, tru[i][val[i]]) for i in range(N)])


HAND_C, OBJ_C, RED = np.array([0.86, 0.76, 0.66]), np.array([0.66, 0.73, 0.84]), np.array([0.62, 0.04, 0.04])


def panel(ax, i, which, rho_lr, view, lim):
    ph = z["ph"][i].astype(np.float32); po = z["po"][i].astype(np.float32) * np.exp(rho_lr)
    v = val[i]; c = (lab[i] < thr).astype(np.float32) if which is None else EST[which][i].astype(np.float32)
    P = np.concatenate([ph, po])
    ctr = np.concatenate([ph[v[:n]], po[v[n:]]]).mean(0) if lim is None else lim[0]
    Q = (P - ctr) * 100  # % of hand depth (1 unit ~ 6 mm at 0.6 m)
    a, b, dax = (0, 1, 2) if view == "front" else (2, 1, 0)
    order = np.argsort(-Q[:, dax]); order = order[v[order]]
    is_h = order < n
    base = np.where(is_h[:, None], HAND_C, OBJ_C)
    col = base * (1 - c[order, None]) + RED * c[order, None]
    ax.scatter(Q[order, a], -Q[order, b], c=col, s=np.where(is_h, 14, 9), linewidths=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ctr


def figure(idx, name, title):
    cols = [("ground truth\n(true depth, true gaps)", None, "y"), ("v6 contact\n(over its depth posterior)", "posterior", "mu"),
            ("predicted gaps alone\n(no placement)", "predicted gap", "mu"), ("no gap head\n(placed at sweep depth)", "sweep depth only", "mu_s")]
    fig, axs = plt.subplots(2 * len(idx), 4, figsize=(13, 6.0 * len(idx)), gridspec_kw={"hspace": 0.05, "wspace": 0.02})
    for r, i in enumerate(idx):
        for vr, view in enumerate(("front", "side")):
            ctr = None
            for cidx, (t, w, rk) in enumerate(cols):
                ax = axs[2 * r + vr, cidx]
                c0 = panel(ax, i, w, float(z[rk][i]), view, None if ctr is None else (ctr,))
                ctr = c0 if ctr is None else ctr
                if r == 0 and vr == 0:
                    ax.set_title(t, fontsize=10)
                if cidx == 0:
                    ax.set_ylabel("camera view" if view == "front" else "side view", fontsize=9)
        k = str(z["keys"][i]).split("__")
        axs[2 * r, 0].text(0, 1.02 if r else 1.32, f"{k[0]}  frame {k[-1]}   depth error: sweep {derr[i]:.2f}%, v6 {derr6[i]:.2f}%   "
                           f"v6 contact F1 {fr_f1[i]:.2f}", transform=axs[2 * r, 0].transAxes, fontsize=9.5, fontweight="bold")
    fig.suptitle(title + "\nhand points tan, object points blue; red = contact (gap < ~6 mm), shade = probability", fontsize=11)
    fig.savefig(out / f"{name}.png", dpi=120, bbox_inches="tight"); plt.close(fig)


tf = np.where(touch)[0]
if len(tf):
    o = tf[np.argsort(fr_f1[tf])]
    q = lambda p: o[min(len(o) - 1, int(p * len(o)))]  # noqa: E731
    figure([q(0.5), q(0.75), q(0.9)], "contact_typical", "Touching frames at the 50th / 75th / 90th percentile of contact F1")
    figure([q(0.1), q(0.25)], "contact_weak", "Touching frames at the 10th / 25th percentile of contact F1")
hf = np.where(hover)[0]
if len(hf):
    figure([hf[len(hf) // 2]], "contact_hover", "A hover frame (no hand point within ~12 mm at true depth)")
