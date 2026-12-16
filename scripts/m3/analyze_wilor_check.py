"""Score frozen WiLoR (wilor_check.py) as the hand localizer against the GT full (amodal) hand.

    python scripts/m3/analyze_wilor_check.py --data DATA --wilor WILOR_OUT --out DIR [--molmo-scored mcrep/]

Target hand per frame, two rules:
  deployed  WiLoR detections of the requested side (detector handedness), conf >= --conf, highest confidence
  oracle    the detection whose box best overlaps the GT full box, any side (how good WiLoR is once it finds the hand)
Scores: found (the chosen hand's mesh box has IoU >= 0.3 with the GT full box); box IoU and cover (padded box holds >= 95%
of the GT full box) for the detector box and the projected-mesh box; mesh silhouette vs the GT full mask (IoU, recall of
the hidden part); projected keypoints vs GT joints (fingertips, palm centre), hidden vs visible, next to the best a
pointer confined to the visible hand could do. Handedness accuracy on oracle matches.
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
from amodal_from_insid3 import cover, pad_box  # noqa: E402
from box_test import box_iou, box_of  # noqa: E402

OCC = ["0-10", "10-30", "30-60", ">60"]
SETS = ["ho3d", "hoi4d", "arctic", "e2"]
GT_TIPS, WL_TIPS = [16, 17, 18, 19, 20], [4, 8, 12, 16, 20]  # mano_fit order vs OpenPose order (thumb..pinky)
GT_PALM, WL_PALM = [0, 1, 4, 7, 10], [0, 5, 9, 17, 13]  # wrist + index, middle, pinky, ring MCP


def rd(p):
    return np.asarray(Image.open(p)) > 127


def md(df):
    return df.round(3).to_markdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--wilor", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--molmo-scored", help="analyze_molmo_check.py output dir (same frames): Molmo3 / v2 head rows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, wo, out = Path(a.data), Path(a.wilor), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = pd.read_parquet(d / "queries.parquet")
    W = pd.read_parquet(wo / "rows.parquet")
    W = W[W.i >= 0]
    # detector class meaning: HO3D targets are all right hands; the class of their best-matching detections = right
    gtbox = {k: box_of(rd(d / "queries" / f"{k}_hand_amodal.png")) for k in qs.key}
    W["iou_gt"] = [box_iou(tuple(b), gtbox[k]) for k, b in zip(W.key, W.det_box)]
    ho = W[W.key.isin(qs.key[qs.dataset_set == "ho3d"])].sort_values("iou_gt").groupby("key").tail(1)
    right_cls = int(ho[ho.iou_gt > 0.5].cls.mode()[0])
    W["side"] = np.where(W.cls == right_cls, "right", "left")
    print(f"detector class {right_cls} = right (from {int((ho.iou_gt > 0.5).sum())} HO3D matches)", flush=True)
    rows, pts = [], []
    for q in qs.itertuples():
        gm, ga = rd(d / "queries" / f"{q.key}_hand.png"), rd(d / "queries" / f"{q.key}_hand_amodal.png")
        hid, gab = ga & ~gm, gtbox[q.key]
        H, Wd = gm.shape
        J = np.load(d / "queries" / f"{q.key}_joints.npy")[:, :2]
        scale = float(np.hypot(gab[2] - gab[0], gab[3] - gab[1]))
        gmd = ndimage.binary_dilation(gm, iterations=2)
        vis_px = np.stack(np.nonzero(gmd)[::-1], 1).astype(np.float64)
        w = W[W.key == q.key]
        cand = {"deployed": w[(w.side == q.side) & (w.conf >= a.conf)].sort_values("conf").tail(1),
                "oracle": w.sort_values("iou_gt").tail(1)}
        for rule, c in cand.items():
            r = {"key": q.key, "set": q.dataset_set, "occ_bin": q.occ_bin, "rule": rule,
                 "hidden_frac": float(hid.sum() / max(ga.sum(), 1)), "n_det": int((w.conf >= a.conf).sum())}
            if not len(c):
                rows.append({**r, "found": False})
                continue
            c = c.iloc[0]
            mm = rd(wo / "mesh" / f"{q.key}_{c.i}.png")
            mb = tuple(c.mesh_box) if c.mesh_box is not None else None
            db = tuple(c.det_box)
            r.update({"found": box_iou(mb, gab) >= 0.3, "conf": c.conf, "side_ok": c.side == q.side,
                      "det_iou": box_iou(db, gab), "mesh_iou": box_iou(mb, gab),
                      "mask_iou": float((mm & ga).sum() / max((mm | ga).sum(), 1)),
                      "hidden_recall": float((mm & hid).sum() / max(hid.sum(), 1)),
                      **{f"det_cov{int(f * 10)}": cover(pad_box(db, f), gab) >= 0.95 for f in (1.0, 1.2, 1.5)},
                      **{f"mesh_cov{int(f * 10)}": cover(pad_box(mb, f), gab) >= 0.95 for f in (1.0, 1.1, 1.2, 1.5)},
                      **{f"mesh_iou{int(f * 10)}": box_iou(pad_box(mb, f), gab) for f in (1.1, 1.2)}})
            rows.append(r)
            if rule == "deployed" and r["found"]:
                kp = np.asarray(json.loads(c.kp2d))
                for kind, gi, wi in (("tip", GT_TIPS, WL_TIPS), ("palm", [GT_PALM], [WL_PALM])):
                    for g_, w_ in zip(gi, wi):
                        t = J[g_].mean(0) if isinstance(g_, list) else J[g_]
                        p = kp[w_].mean(0) if isinstance(w_, list) else kp[w_]
                        u, v = t
                        if not (0 <= u < Wd and 0 <= v < H):
                            continue
                        dv = float(np.min(np.linalg.norm(vis_px - t, axis=1))) / scale if len(vis_px) else np.inf
                        pts.append({"set": q.dataset_set, "kind": kind, "visible": bool(gmd[int(v), int(u)]),
                                    "d_pred": float(np.linalg.norm(p - t)) / scale, "d_visible_only": dv})
    R, P = pd.DataFrame(rows), pd.DataFrame(pts)
    R.to_parquet(out / "rows.parquet")
    P.to_parquet(out / "points.parquet")
    L = ["# Frozen WiLoR as the hand localizer\n", f"{len(qs)} frames; detector class {right_cls} = right; "
         f"deployed = requested side, conf >= {a.conf}, highest confidence.\n"]
    f = R.groupby(["rule", "set"]).agg(found=("found", "mean"), side_ok=("side_ok", "mean"), n=("found", "size"))
    L += ["## Found the target hand (mesh box IoU >= 0.3 with the GT full box)\n",
          md(f.unstack("rule").reindex(SETS)), ""]
    L += ["**found by hand-occlusion bin (deployed)**\n",
          md(R[R.rule == "deployed"].groupby(["set", "occ_bin"]).found.mean().unstack().reindex(index=SETS, columns=OCC)), ""]
    fd = R[R.found.astype(bool)]
    cols = ["det_iou", "mesh_iou", "mesh_iou11", "mesh_iou12", "det_cov12", "det_cov15", "mesh_cov10", "mesh_cov11",
            "mesh_cov12", "mesh_cov15", "mask_iou"]
    L += ["## Localization once found (frames where the deployed hand is the target)\n",
          md(fd[fd.rule == "deployed"].groupby("set")[cols].mean().reindex(SETS)), ""]
    dep = R[R.rule == "deployed"].copy()
    for c_ in ("mesh_iou", "mesh_cov12", "mesh_cov15"):
        dep[c_] = dep[c_].fillna(0).astype(float)
    L += ["## End to end (misses count as 0): mesh box by hand-occlusion bin\n",
          "**IoU with the GT full box**\n",
          md(dep.groupby(["set", "occ_bin"]).mesh_iou.mean().unstack().reindex(index=SETS, columns=OCC)),
          "", "**cover at 1.2x**\n",
          md(dep.groupby(["set", "occ_bin"]).mesh_cov12.mean().unstack().reindex(index=SETS, columns=OCC)), ""]
    oc = fd[(fd.rule == "deployed") & (fd.hidden_frac >= 0.1)]
    L += ["## Hidden part: mesh silhouette on frames with >= 10% of the hand hidden (deployed, found)\n",
          md(oc.groupby("set")[["mask_iou", "hidden_recall"]].mean().reindex(SETS)), ""]
    if len(P):
        P["hit_pred"], P["hit_vis_only"] = P.d_pred <= 0.1, P.d_visible_only <= 0.1
        L += ["## Keypoints vs GT joints (distance / GT full-box diagonal; hit = within 0.1)\n",
              "hit_vis_only: the nearest visible hand pixel, the best a pointer confined to the visible hand could do.\n",
              md(P.groupby(["kind", "visible", "set"]).agg(n=("d_pred", "size"), hit_pred=("hit_pred", "mean"),
                                                            hit_vis_only=("hit_vis_only", "mean"),
                                                            med_d_pred=("d_pred", "median"),
                                                            med_d_vis_only=("d_visible_only", "median"))), ""]
    if a.molmo_scored and Path(a.molmo_scored, "pad.parquet").exists():
        B = pd.read_parquet(Path(a.molmo_scored) / "pad.parquet")
        B = B[(B.part == "hand") & B.method.isin(["hand_side", "gt_visible"]) & B.pad.isin([1.0, 1.2, 1.5])]
        L += ["## Comparison on the same frames: padded visible-mask boxes (Molmo3 left/right hand, true visible mask)\n",
              "**cover**\n", md(B.groupby(["method", "set", "pad"]).cover.mean().unstack("pad")), "",
              "**IoU**\n", md(B.groupby(["method", "set", "pad"]).iou.mean().unstack("pad")), ""]
    lat = wo / "latency.parquet"
    if lat.exists():
        lt = pd.read_parquet(lat)
        L += ["## Latency (batch 1, per frame)\n", md(lt[["detector_s", "wilor_s", "n_hands"]].describe().T), ""]
    (out / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
