"""Two-pass INSID3 (GPU): run INSID3 again on a crop around its own first-pass detection, map the mask back.

Pass 1 = the box test's full-frame masks (box_test.py, <key>_<part>_k<shots>.png). Per query frame and part (hand;
the grasped object), pass 2 crops a square around the pass-1 box (big_components rule, side = pad x the longer
side, zeros outside the frame), runs INSID3 with the same k references on that crop, and pastes the mask back into
the frame. An empty pass 1 stays empty. Variants (--variants name=pad:refmode,...): refmode "full" = the reference
frames as in pass 1; "crop" = each reference cropped the same way around its GT mask, so query and references are at
a similar scale.

Out: <out>/<variant>/masks/<key>_<part>_k<shots>.png (box-test layout: train_prompted.py --val-sets reads it) and
<out>/rows.parquet: per (key, part, pass) the INSID3 box, mask IoU vs the GT visible mask, and box IoU / coverage of
the GT amodal box at several paddings (INSID3 alone as the amodal box, no head).

    python two_pass.py --data /workspace/data --pass1 /workspace/insid3_masks --insid3 /workspace/insid3 \\
        --dinov3 /workspace/dinov3 --weights dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth --out /workspace/out
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from amodal_from_insid3 import big_components, cover, crop_geom, pad_box
from box_test import box_iou, box_of

PADS = (1.0, 1.2, 1.5, 2.0)


def crop_sq(arr, ax, ay, n):
    """Frame array [H,W(,C)] -> the n x n window at (ax, ay), zeros outside the frame (no resize)."""
    H, W = arr.shape[:2]
    c = np.zeros((n, n) + arr.shape[2:], arr.dtype)
    sx0, sy0, sx1, sy1 = max(0, ax), max(0, ay), min(W, ax + n), min(H, ay + n)
    if sx1 > sx0 and sy1 > sy0:
        c[sy0 - ay:sy1 - ay, sx0 - ax:sx1 - ax] = arr[sy0:sy1, sx0:sx1]
    return c


def paste(m, ax, ay, n, H, W):
    out = np.zeros((H, W), bool)
    sx0, sy0, sx1, sy1 = max(0, ax), max(0, ay), min(W, ax + n), min(H, ay + n)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0:sy1, sx0:sx1] = m[sy0 - ay:sy1 - ay, sx0 - ax:sx1 - ax]
    return out


def score(m, gvis, gab):
    b = box_of(big_components(m)) if m.any() else None
    r = {"empty": b is None, "box": list(b) if b else None,
         "mask_iou": float((m & gvis).sum() / max((m | gvis).sum(), 1)), "box_iou_vis": box_iou(b, box_of(gvis)),
         "box_iou_amodal": box_iou(b, gab)}
    r.update({f"cov{int(round(f * 10))}": cover(pad_box(b, f), gab) >= 0.95 for f in PADS})
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pass1", required=True, help="box_test.py masks dir")
    ap.add_argument("--insid3", required=True)
    ap.add_argument("--dinov3", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--variants", default="p15_full=1.5:full,p15_crop=1.5:crop,p25_crop=2.5:crop")
    ap.add_argument("--image-size", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    sys.path.insert(0, a.insid3)
    from models.insid3 import INSID3
    torch.set_grad_enabled(False)
    d, p1, out = Path(a.data), Path(a.pass1), Path(a.out)
    variants = [(n, float(v.split(":")[0]), v.split(":")[1]) for n, v in (x.split("=") for x in a.variants.split(","))]
    for n, _, _ in variants:
        (out / n / "masks").mkdir(parents=True, exist_ok=True)
    enc = torch.hub.load(a.dinov3, "dinov3_vitl16", source="local", weights=a.weights)
    model = INSID3(encoder=enc, image_size=a.image_size, resize_to_orig_size=True, device="cuda").to("cuda").eval()
    refs = pd.read_parquet(d / "refs.parquet")
    qs = pd.read_parquet(d / "queries.parquet")
    if a.limit:
        qs = qs.head(a.limit)
    rd = lambda p: np.asarray(Image.open(p)) > 127  # noqa: E731
    ref_cache = {}

    def ref_set(cls, part, mode, pad):
        key = (cls, mode, pad)
        if key not in ref_cache:
            out_ = []
            for k in refs[refs.cls == cls].sort_values("shot").head(a.shots).key:
                im, m = np.asarray(Image.open(d / "refs" / f"{k}.jpg").convert("RGB")), rd(d / "refs" / f"{k}_{part}.png")
                if mode == "crop" and m.any():
                    ax, ay, n = crop_geom(box_of(m), pad)
                    im, m = crop_sq(im, ax, ay, n), crop_sq(m, ax, ay, n)
                out_.append((Image.fromarray(im), Image.fromarray(m.astype(np.uint8) * 255)))
            ref_cache[key] = out_
        return ref_cache[key]

    rows, t0 = [], time.time()
    for i, q in enumerate(qs.itertuples()):
        img = np.asarray(Image.open(d / "queries" / f"{q.key}.jpg").convert("RGB"))
        H, W = img.shape[:2]
        for cls, part in (("hand", "hand"), (q.grasp_obj, "obj")):
            gvis, gab = rd(d / "queries" / f"{q.key}_{part}.png"), box_of(rd(d / "queries" / f"{q.key}_{part}_amodal.png"))
            m1 = rd(p1 / f"{q.key}_{part}_k{a.shots}.png")
            if gab is None:  # nothing to score, but the head eval still reads a mask for every frame: keep pass 1
                for name, _, _ in variants:
                    Image.fromarray(m1.astype(np.uint8) * 255).save(out / name / "masks" / f"{q.key}_{part}_k{a.shots}.png")
                continue
            base = {"key": q.key, "part": part, "occ_bin": q.occ_bin, "gt_amodal_box": list(gab)}
            rows.append({**base, "pass": "p1", **score(m1, gvis, gab)})
            b1 = box_of(big_components(m1)) if m1.any() else None
            for name, pad, mode in variants:
                ts = time.time()
                if b1 is None:
                    m2 = np.zeros_like(m1)
                else:
                    ax, ay, n = crop_geom(b1, pad)
                    for ri, rm in ref_set(cls, part, mode, pad):
                        model.set_reference(ri, rm)
                    model.set_target(Image.fromarray(crop_sq(img, ax, ay, n)))
                    pm = model.segment()
                    pm = (pm.cpu().numpy() if hasattr(pm, "cpu") else np.asarray(pm)).astype(bool)
                    if pm.shape != (n, n):
                        pm = np.asarray(Image.fromarray(pm.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127
                    m2 = paste(pm, ax, ay, n, H, W)
                Image.fromarray(m2.astype(np.uint8) * 255).save(out / name / "masks" / f"{q.key}_{part}_k{a.shots}.png")
                rows.append({**base, "pass": name, **score(m2, gvis, gab), "seconds": time.time() - ts})
        if (i + 1) % 50 == 0 or i + 1 == len(qs):
            df = pd.DataFrame(rows)
            df.to_parquet(out / "rows.parquet")
            print(f"{i + 1}/{len(qs)} queries, {time.time() - t0:.0f}s", flush=True)
            print(df.groupby(["part", "pass"])[["mask_iou", "box_iou_amodal", "cov15", "empty"]].mean().round(3).to_string(),
                  flush=True)


if __name__ == "__main__":
    main()
