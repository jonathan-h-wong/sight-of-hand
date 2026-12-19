"""Score Molmo3 zero-shot (molmo_check.py) on the M3 deployed-box check frames against INSID3 and the frozen head.

    python scripts/m3/analyze_molmo_check.py --data DATA --molmo MOLMO_OUT --insid3-masks INSID3_OUT/masks \\
        --head-insid3 v2/eval_rows.pkl [--head-molmo v2_molmo/eval_rows.pkl] --out DIR

Sections: (A) visible masks: IoU vs GT modal, miss (IoU < 0.3), empty; (B) wrong-target rate on two-hand data;
(C) amodal prompts: IoU vs GT amodal mask and recall of the hidden part (amodal minus modal); (D) points: GT fingertips /
palm centre (projected joints), hidden vs visible, against the best a visible-only pointer could do; (E) padding: the
box of a visible mask (GT oracle, Molmo3, INSID3) scaled about its centre vs the GT amodal box, next to the learned
head. Masks use the prompted head's prompt rule (components >= 20% of the largest) before scoring.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "insid3"))
from amodal_from_insid3 import big_components, cover, pad_box  # noqa: E402
from box_test import box_iou, box_of  # noqa: E402

OCC = ["0-10", "10-30", "30-60", ">60"]
SETS = ["ho3d", "hoi4d", "arctic", "e2"]
PADS = [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]
TIPS = [16, 17, 18, 19, 20]  # thumb, index, middle, ring, pinky (mano_fit order)
PALM = [0, 1, 4, 7, 10]  # wrist + index/middle/pinky/ring MCP: palm centre = their mean


def rd(p):
    return np.asarray(Image.open(p)) > 127 if Path(p).exists() else None


def iou(p, g):
    u = (p | g).sum()
    return float((p & g).sum() / u) if u else 0.0


def md(df, fmt=3):
    return df.round(fmt).to_markdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--molmo", required=True)
    ap.add_argument("--insid3-masks", required=True)
    ap.add_argument("--head-insid3")
    ap.add_argument("--head-molmo")
    ap.add_argument("--latency")
    ap.add_argument("--reuse", action="store_true", help="report from <out>/*.parquet of an earlier run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, mo, im, out = Path(a.data), Path(a.molmo), Path(a.insid3_masks), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = pd.read_parquet(d / "queries.parquet")
    pts_rows = pd.read_parquet(mo / "rows.parquet").drop_duplicates(["key", "mode"], keep="last")
    pts_of = {(r.key, r.mode): json.loads(r.points) for r in pts_rows.itertuples()}
    R, P, B, Pt = [], [], [], []
    for q in ([] if a.reuse else qs.itertuples()):
        base = {"key": q.key, "set": q.dataset_set, "occ_bin": q.occ_bin, "side": q.side}
        for part in ("hand", "obj"):
            gm, ga = rd(d / "queries" / f"{q.key}_{part}.png"), rd(d / "queries" / f"{q.key}_{part}_amodal.png")
            gab, hid = box_of(ga), ga & ~gm
            preds = {"insid3_k5": rd(im / f"{q.key}_{part}_k5.png")}
            modes = (["hand_any", "hand_side", "hand_amodal"] if part == "hand"
                     else ["obj_name", "obj_held", "obj_held_side", "obj_amodal"])
            for m in modes:
                preds[m] = rd(mo / "masks" / f"{q.key}_{m}.png")
            if part == "obj":  # deployed object rule: held by <side> hand, else the name, else INSID3
                fb = preds["obj_held_side"]
                for alt in (preds["obj_name"], preds["insid3_k5"]):
                    if fb is not None and not fb.any() and alt is not None:
                        fb = alt
                preds["obj_fallback"] = fb
            for meth, pm in preds.items():
                if pm is None:
                    continue
                pm = big_components(pm, 0.2) if pm.any() else pm
                r = {**base, "part": part, "method": meth, "empty": not pm.any(),
                     "iou_modal": iou(pm, gm), "iou_amodal": iou(pm, ga),
                     "in_target": float((pm & ga).sum() / max(pm.sum(), 1)),
                     "hidden_frac": float(hid.sum() / max(ga.sum(), 1)),
                     "hidden_recall": float((pm & hid).sum() / max(hid.sum(), 1)),
                     "box_iou_amodal": box_iou(box_of(pm), gab)}
                R.append(r)
                if meth in ("insid3_k5", "hand_side", "obj_fallback", "hand_amodal", "obj_amodal"):
                    b = box_of(pm)
                    for f in PADS:
                        B.append({**base, "part": part, "method": meth, "pad": f,
                                  "cover": cover(pad_box(b, f), gab) >= 0.95, "iou": box_iou(pad_box(b, f), gab)})
            gb = box_of(gm)  # oracle: the true visible mask
            for f in PADS:
                B.append({**base, "part": part, "method": "gt_visible", "pad": f,
                          "cover": cover(pad_box(gb, f), gab) >= 0.95, "iou": box_iou(pad_box(gb, f), gab)})
            if part == "hand":
                J = np.load(d / "queries" / f"{q.key}_joints.npy")
                H, W = gm.shape
                scale = float(np.hypot(gab[2] - gab[0], gab[3] - gab[1]))
                vis_px = np.stack(np.nonzero(ndimage.binary_dilation(gm, iterations=2))[::-1], 1).astype(np.float64)
                for kind, targets in (("tip", [J[i, :2] for i in TIPS]), ("palm", [J[PALM, :2].mean(0)])):
                    pp = np.asarray(pts_of.get((q.key, "pts_tips" if kind == "tip" else "pts_palm"), []), np.float64)
                    for t in targets:
                        u, v = t
                        if not (0 <= u < W and 0 <= v < H):
                            continue
                        visible = bool(ndimage.binary_dilation(gm, iterations=2)[int(v), int(u)])
                        dp = float(np.min(np.linalg.norm(pp - t, axis=1))) / scale if len(pp) else np.inf
                        dv = float(np.min(np.linalg.norm(vis_px - t, axis=1))) / scale if len(vis_px) else np.inf
                        Pt.append({**base, "kind": kind, "visible": visible, "d_pred": dp, "d_visible_only": dv,
                                   "n_points": len(pp)})
                pp = np.asarray(pts_of.get((q.key, "pts_tips"), []), np.float64)
                for u, v in pp:
                    if 0 <= u < W and 0 <= v < H:
                        P.append({**base, "in_amodal": bool(ga[int(v), int(u)]), "in_hidden": bool(hid[int(v), int(u)]),
                                  "hidden_frac": float(hid.sum() / max(ga.sum(), 1))})
    if a.reuse:  # re-render the report from the scored tables
        R, B, Pt, P = (pd.read_parquet(out / f"{n}.parquet") for n in ("rows", "pad", "points", "point_hits"))
    else:
        R, B, Pt, P = pd.DataFrame(R), pd.DataFrame(B), pd.DataFrame(Pt), pd.DataFrame(P)
        for n, df in (("rows", R), ("pad", B), ("points", Pt), ("point_hits", P)):
            df.to_parquet(out / f"{n}.parquet")
    L = ["# Molmo3-8B zero-shot on the M3 check frames\n",
         f"{len(qs)} frames: " + ", ".join(f"{s} {int((qs.dataset_set == s).sum())}" for s in SETS) + ".\n"]

    # A: visible masks
    t = R.groupby(["part", "method", "set"]).agg(iou=("iou_modal", "mean"), miss=("iou_modal", lambda x: (x < 0.3).mean()),
                                                 empty=("empty", "mean"))
    L += ["## A. Visible masks (IoU vs GT visible mask; miss = IoU < 0.3)\n"]
    for metric in ("iou", "miss", "empty"):
        L += [f"**{metric}**\n", md(t[metric].unstack("set").reindex(columns=SETS)), ""]
    main_ = R[R.method.isin(["insid3_k5", "hand_side", "obj_fallback"])]
    L += ["**IoU by hand-occlusion bin** (INSID3 k5 vs Molmo3: side-specific hand, object fallback)\n",
          md(main_.groupby(["part", "method", "set", "occ_bin"]).iou_modal.mean().unstack("occ_bin")
             .reindex(columns=OCC)), ""]

    # B: wrong target
    w = R[R.method.isin(["insid3_k5", "hand_any", "hand_side"]) & (R.part == "hand")].copy()
    w["wrong"] = ~w.empty & (w.in_target < 0.2)
    w["spill"] = ~w.empty & (w.in_target < 0.6)
    L += ["## B. Hand target: share of answers mostly outside the target hand's full mask\n",
          "wrong = < 20% of predicted pixels on the target hand (other hand / elsewhere); spill = < 60% (e.g. forearm, "
          "both hands).\n",
          md(w.groupby(["method", "set"])[["wrong", "spill", "empty"]].mean().unstack("method")), ""]

    # C: amodal prompts
    occl = R[R.hidden_frac >= 0.1]
    c = occl[occl.method.isin(["hand_side", "hand_amodal", "obj_fallback", "obj_amodal", "insid3_k5"])]
    L += ["## C. Amodal prompts on frames with >= 10% of the part hidden\n",
          "hidden_recall = share of the hidden part (full minus visible) the mask covers; in_target = precision vs the "
          "full mask.\n",
          md(c.groupby(["part", "method", "set"])[["iou_amodal", "hidden_recall", "in_target", "iou_modal"]].mean()),
          "", "frames: " + json.dumps({f"{p}/{st}": int(n) for (p, st), n in
                                          occl[occl.method == "insid3_k5"].groupby(["part", "set"]).size().items()}), ""]

    # D: points
    if len(Pt):
        Pt["hit_pred"] = Pt.d_pred <= 0.1
        Pt["hit_vis_only"] = Pt.d_visible_only <= 0.1
        L += ["## D. Points vs GT joints (distance in units of the hand's full-box diagonal; hit = within 0.1)\n",
              "d_visible_only / hit_vis_only: the nearest visible hand pixel, i.e. the best any pointer confined to "
              "the visible hand could do. For hidden joints, beating it means pointing into the occluded part.\n",
              md(Pt.groupby(["kind", "visible", "set"]).agg(n=("d_pred", "size"), hit_pred=("hit_pred", "mean"),
                                                             hit_vis_only=("hit_vis_only", "mean"),
                                                             med_d_pred=("d_pred", "median"),
                                                             med_d_vis_only=("d_visible_only", "median"))), ""]
        if len(P):
            L += ["Fingertip points that land on the target hand's hidden part (frames with >= 20% of the hand hidden):\n",
                  md(P[P.hidden_frac >= 0.2].groupby("set")[["in_amodal", "in_hidden"]].mean()), ""]
        L += ["points returned per fingertip prompt: " + json.dumps(
            pts_rows[pts_rows["mode"] == "pts_tips"].n_points.describe()[["mean", "50%"]].round(2).to_dict()), ""]

    # E: padding
    L += ["## E. Padding a visible-mask box vs the GT full (amodal) box\n",
          "cover = padded box contains >= 95% of the GT full box; gt_visible = padding the true visible mask (the best "
          "any padding rule on visible masks can do).\n"]
    for part in ("hand", "obj"):
        e = B[B.part == part].groupby(["method", "set", "pad"]).agg(cover=("cover", "mean"), iou=("iou", "mean"))
        L += [f"**{part}: cover**\n", md(e.cover.unstack("pad")), "", f"**{part}: IoU with the full box**\n",
              md(e.iou.unstack("pad")), ""]
    g = B[B.method == "gt_visible"].groupby(["part", "occ_bin", "pad"]).cover.mean().unstack("pad")
    L += ["**Oracle (true visible mask) cover by hand-occlusion bin**\n", md(g), ""]
    for name, f in (("INSID3 prompts", a.head_insid3), ("Molmo3 prompts", a.head_molmo)):
        if f and Path(f).exists():
            h = pd.read_pickle(f)
            h = h[h.prompt == "insid3"].merge(qs[["key", "dataset_set"]], on="key")
            L += [f"**Learned head (v2, DexYCB-trained) with {name}, box at p=0.3**\n",
                  md(h.groupby(["part", "dataset_set"])[["iou_t03", "cov10_t03", "cov12_t03", "cov15_t03"]].mean()), ""]
    if a.latency and Path(a.latency).exists():
        lat = pd.read_parquet(a.latency)
        L += ["## Latency (batch 1, one frame, CUDA-synchronized)\n",
              md(lat.groupby("mode").seconds.describe(percentiles=[0.5, 0.9])[["count", "mean", "50%", "90%"]]), ""]
    (out / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
