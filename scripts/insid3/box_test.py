"""INSID3 box test (GPU): one-shot / few-shot in-context segmentation of the hand and the grasped object on DexYCB
s0 val frames, scored by box IoU of the predicted mask's bounding box against the GT modal mask's box.

Data from prep_box_test.py (<data>/refs, <data>/queries, refs.parquet, queries.parquet). Per query frame and class
(hand; its grasped object category), INSID3 gets the class's first k reference frames (image + GT modal mask) and
the full query frame, and returns a mask at the frame's resolution.

Per (query, class, shots) row: box IoU vs the GT modal box and vs the GT amodal box, for two box rules (all
predicted pixels; largest connected component), mask IoU vs the modal mask, predicted area, and empty flag.
Overlays for the first --n-vis queries per class: frame with GT box (green), predicted box (red), predicted mask.

    python box_test.py --data /workspace/data --insid3 /workspace/insid3 --dinov3 /workspace/dinov3 \\
        --weights dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth --shots 1,5 --out /workspace/out
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def box_of(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def largest_cc(m):
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    sz = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sz)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--insid3", required=True)
    ap.add_argument("--dinov3", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--shots", default="1,5")
    ap.add_argument("--image-size", type=int, default=1024)
    ap.add_argument("--n-vis", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    sys.path.insert(0, a.insid3)
    from models.insid3 import INSID3
    torch.set_grad_enabled(False)
    d, out = Path(a.data), Path(a.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    enc = torch.hub.load(a.dinov3, "dinov3_vitl16", source="local", weights=a.weights)  # file name carries the sha256 prefix
    model = INSID3(encoder=enc, image_size=a.image_size, resize_to_orig_size=True, device=a.device).to(a.device).eval()
    for p in model.parameters():
        p.requires_grad = False
    refs = pd.read_parquet(d / "refs.parquet")
    qs = pd.read_parquet(d / "queries.parquet")
    if a.limit:
        qs = qs.head(a.limit)
    shots = [int(s) for s in a.shots.split(",")]
    print(f"{len(qs)} queries, shots {shots}, image size {a.image_size}, device {torch.cuda.get_device_name() if a.device == 'cuda' else a.device}", flush=True)
    load = lambda p: Image.open(p).convert("RGB")  # noqa: E731
    mask = lambda p: np.asarray(Image.open(p)) > 127  # noqa: E731
    ref_cache = {}

    def ref(cls, k, part):
        r = refs[refs.cls == cls].sort_values("shot").head(k)
        out_ = []
        for key in r.key:
            if (key, part) not in ref_cache:
                ref_cache[(key, part)] = (load(d / "refs" / f"{key}.jpg"),
                                          Image.fromarray(mask(d / "refs" / f"{key}_{part}.png").astype(np.uint8) * 255))
            out_.append(ref_cache[(key, part)])
        return out_

    rows, nvis, t0 = [], {}, time.time()
    for i, q in enumerate(qs.itertuples()):
        img = load(d / "queries" / f"{q.key}.jpg")
        for cls, part in ((getattr(q, "hand_cls", "hand"), "hand"), (q.grasp_obj, "obj")):  # hand_cls: per-dataset refs
            gm = mask(d / "queries" / f"{q.key}_{part}.png")
            ga = mask(d / "queries" / f"{q.key}_{part}_amodal.png")
            gb, gab = box_of(gm), box_of(ga)
            for k in shots:
                ts = time.time()
                for ri, rm in ref(cls, k, part):
                    model.set_reference(ri, rm)
                model.set_target(img)
                pm = model.segment()
                pm = (pm.cpu().numpy() if hasattr(pm, "cpu") else np.asarray(pm)).astype(bool)
                if pm.shape != gm.shape:  # safety: back to the frame size
                    pm = np.asarray(Image.fromarray(pm.astype(np.uint8) * 255).resize(gm.shape[::-1], Image.NEAREST)) > 127
                cc = largest_cc(pm) if pm.any() else pm
                b_all, b_cc = box_of(pm), box_of(cc)
                inter, uni = (pm & gm).sum(), (pm | gm).sum()
                rows.append({"key": q.key, "cls": cls, "part": part, "shots": k, "grasp_obj": q.grasp_obj,
                             "side": q.side, "dataset": getattr(q, "dataset_set", "dexycb"), "occ_bin": q.occ_bin, "hand_hidden": q.hand_hidden,
                             "obj_occluded_by_hand_frac": q.obj_occluded_by_hand_frac,
                             "gt_px": int(gm.sum()), "pred_px": int(pm.sum()), "empty": not pm.any(),
                             "mask_iou": float(inter / max(uni, 1)),
                             "box_iou": box_iou(b_all, gb), "box_iou_cc": box_iou(b_cc, gb),
                             "box_iou_amodal": box_iou(b_all, gab), "box_iou_cc_amodal": box_iou(b_cc, gab),
                             "seconds": time.time() - ts})
                Image.fromarray(pm.astype(np.uint8) * 255).save(out / "masks" / f"{q.key}_{part}_k{k}.png")
                vk = (cls, k)
                if nvis.get(vk, 0) < a.n_vis:
                    nvis[vk] = nvis.get(vk, 0) + 1
                    im = np.asarray(img).astype(np.float32)
                    im[pm] = im[pm] * 0.5 + np.array([255, 60, 60]) * 0.5
                    v = Image.fromarray(im.astype(np.uint8))
                    dr = ImageDraw.Draw(v)
                    if gb:
                        dr.rectangle(gb, outline=(0, 255, 0), width=3)
                    if b_all:
                        dr.rectangle(b_all, outline=(255, 0, 0), width=2)
                    if b_cc and b_cc != b_all:
                        dr.rectangle(b_cc, outline=(255, 200, 0), width=2)
                    dr.text((6, 6), f"{cls} k={k} boxIoU {rows[-1]['box_iou']:.2f} / cc {rows[-1]['box_iou_cc']:.2f}",
                            fill=(255, 255, 255))
                    v.save(out / "vis" / f"{cls}_k{k}_{q.key[-30:]}.jpg", quality=88)
        if (i + 1) % 25 == 0:
            df = pd.DataFrame(rows)
            df.to_parquet(out / "rows.parquet")
            print(f"{i + 1}/{len(qs)} queries, {time.time() - t0:.0f}s; mean box IoU (cc) "
                  + json.dumps({f"{p}/k{k}": v for (p, k), v in df.groupby(["part", "shots"]).box_iou_cc.mean().round(3).items()}),
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    g = df.groupby(["part", "shots"])
    summ = g[["box_iou", "box_iou_cc", "box_iou_amodal", "mask_iou", "empty", "seconds"]].mean().round(3)
    summ["frac_box_cc>=0.5"] = g.box_iou_cc.apply(lambda x: (x >= 0.5).mean()).round(3)
    summ["frac_box_cc>=0.7"] = g.box_iou_cc.apply(lambda x: (x >= 0.7).mean()).round(3)
    print(summ.to_string(), flush=True)


if __name__ == "__main__":
    main()
