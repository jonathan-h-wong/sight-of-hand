"""Deployed-box errors on the M3 held-out val frames, in the jitter.json format make_boxes_m3.py resamples.

Deployed boxes (all frozen models):
  hand  WiLoR projected-mesh box (requested side by detector handedness, conf >= 0.3, highest confidence);
        when WiLoR finds no such hand, the box of the Molmo3 "Segment the <side> hand." mask
  obj   box of the Molmo3 held-object mask ("the object the <side> hand is holding", name fallback)
Each part's box is scaled by one pad factor, chosen so the median log side ratio vs the GT full (amodal) box is 0, as
for the DexYCB v2 head boxes the current jitter.json was measured on. Frames where a part has no box at all count as
misses and are resampled as a whole-image-centre box is not meaningful: they are reported, not put in the triples.

    python scripts/m3/deployed_box_errors.py --q <headval dir> --wilor <wlout/m3val> --molmo <m3val molmo dir> \
        --ref-jitter jitter_v2.json --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "insid3"))
from sight_of_hand.joint import boxcrop as BC  # noqa: E402
from box_test import box_iou, box_of  # noqa: E402

RIGHT_CLS = 1  # WiLoR detector class for right hands (checked on HO3D in analyze_wilor_check.py)


def rd(p):
    return np.asarray(Image.open(p)) > 127 if Path(p).exists() else None


def pad(b, f):
    cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * f, (b[3] - b[1]) * f
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def farm(dx, dy, ls):
    """A far miss: centre off by more than half the GT side, or side length off by more than 2x."""
    return (np.maximum(np.abs(dx), np.abs(dy)) > 0.5) | (np.abs(ls) > np.log(2))


def summ(e, far):
    dx, dy, ls = (np.asarray(e[k]) for k in ("dx", "dy", "logscale"))
    c = np.r_[dx, dy]
    return {"n": len(dx), "centre_rsd": float(np.sqrt(np.median(c ** 2))), "centre_rms": float(np.sqrt(np.mean(c ** 2))),
            "logscale_rsd": float(np.sqrt(np.median((ls - np.median(ls)) ** 2))), "logscale_sd": float(ls.std()),
            "far_miss": float(np.mean(far)), "p95_abs_centre": float(np.percentile(np.abs(c), 95)),
            "p5_logscale": float(np.percentile(ls, 5)), "p95_logscale": float(np.percentile(ls, 95))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q", required=True)
    ap.add_argument("--wilor", required=True)
    ap.add_argument("--molmo", required=True)
    ap.add_argument("--ref-jitter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()
    q, out = Path(a.q), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = pd.read_parquet(q / "queries.parquet")
    qs = qs[qs.dataset_set != "e2"]  # E2 is the test set
    W = pd.read_parquet(Path(a.wilor) / "rows.parquet")
    W["side"] = np.where(W.cls == RIGHT_CLS, "right", "left")
    raw = []
    for r in qs.itertuples():
        gh = box_of(rd(q / "queries" / f"{r.key}_hand_amodal.png"))
        go = box_of(rd(q / "queries" / f"{r.key}_obj_amodal.png"))
        w = W[(W.key == r.key) & (W.side == r.side) & (W.conf >= a.conf)].sort_values("conf").tail(1)
        mh = rd(Path(a.molmo) / f"{r.key}_hand_k5.png")
        mo = rd(Path(a.molmo) / f"{r.key}_obj_k5.png")
        if len(w) and w.iloc[0].mesh_box is not None:
            bh, src = tuple(map(float, w.iloc[0].mesh_box)), "wilor"
        else:
            bh, src = (box_of(mh) if mh is not None else None), "molmo"
        bo = box_of(mo) if mo is not None else None
        raw.append({"key": r.key, "set": r.dataset_set, "occ_bin": r.occ_bin, "hand_src": src if bh else "none",
                    "gt_hand": gh, "gt_obj": go, "hand": bh, "obj": bo})
    R = pd.DataFrame(raw)
    ref = json.loads(Path(a.ref_jitter).read_text())
    res, js = {"pad": {}, "sets": {}}, {}
    for p in ("hand", "obj"):
        ok = R[R[p].notna() & R[f"gt_{p}"].notna()]
        st = BC.box_error_stats(list(ok[p]), list(ok[f"gt_{p}"]))
        f = float(np.exp(-np.median(st["logscale"])))
        res["pad"][p] = f
        pb = [pad(b, f) for b in ok[p]]
        st = BC.box_error_stats(pb, list(ok[f"gt_{p}"]))
        R.loc[ok.index, f"{p}_iou"] = [box_iou(b, g) for b, g in zip(pb, ok[f"gt_{p}"])]
        for k in ("dx", "dy", "logscale"):
            R.loc[ok.index, f"{p}_{k}"] = st[k]
        R[f"{p}_far"] = farm(R[f"{p}_dx"], R[f"{p}_dy"], R[f"{p}_logscale"])  # missing boxes are not far misses
        js[p] = {"dx": [float(x) for x in st["dx"]], "dy": [float(x) for x in st["dy"]],
                 "logscale": [float(x) for x in st["logscale"]], "n": len(ok), "pad": f,
                 "source": ("WiLoR mesh box (Molmo3 side-hand fallback)" if p == "hand" else "Molmo3 held-object mask box")
                 + f" x{f:.3f} vs GT amodal box, M3 val frames (HO3D, HOI4D, ARCTIC)"}
        for s, g in [("all", R)] + list(R.groupby("set")):
            gg = g[g[f"{p}_dx"].notna()]
            res["sets"].setdefault(s, {})[p] = {**summ({k: gg[f"{p}_{k}"] for k in ("dx", "dy", "logscale")},
                                                     g[f"{p}_far"]), "missing": float(g[p].isna().mean())}
        rf = ref[p]
        res["sets"].setdefault("dexycb_v2_ref", {})[p] = summ(rf, farm(*(np.asarray(rf[k]) for k in ("dx", "dy", "logscale"))))
    res["hand_src"] = R.groupby("set").hand_src.value_counts(normalize=True).round(3).to_dict()
    res["hand_src"] = {f"{k[0]}:{k[1]}": v for k, v in res["hand_src"].items()}
    (out / "jitter_m3_deployed.json").write_text(json.dumps(js))
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    R.drop(columns=["gt_hand", "gt_obj", "hand", "obj"]).to_parquet(out / "rows.parquet")
    L = [f"pads: {res['pad']}", f"hand source: {res['hand_src']}"]
    for p in ("hand", "obj"):
        L.append(f"\n{p}")
        L.append(pd.DataFrame({s: v[p] for s, v in res["sets"].items()}).T.round(3).to_string())
    print("\n".join(L))


if __name__ == "__main__":
    main()
