"""INSID3 detections -> amodal mask model -> amodal boxes (GPU). The amodal model (sight_of_hand.amodal_net, frozen,
trained on crops framed by the GT amodal hand+object union box x1.2) sees a crop framed by INSID3's hand + object
predictions instead, and its amodal channels give each part's full-extent box.

Crops per query frame (square, side = pad x the longer side of the union box, centred, resized to 512):
  gt      GT amodal union, pad 1.2: the model's training framing (upper bound for the crop)
  ins12   union of INSID3's hand and object boxes, pad 1.2
  ins15   same, pad 1.5 (INSID3 boxes are visible-only, so smaller than the amodal union under occlusion)
Box rules on an amodal channel (p > 0.5): 'raw' keeps the components with area >= 20% of the largest; 'gated' keeps
the components that touch INSID3's mask of that part (dilated), falling back to 'raw' when none do. Gating uses the
INSID3 mask as a test-time prompt: it picks the hand / the grasped object when the crop holds several candidates.
Scored against the GT amodal box (frame coordinates, clipped to the frame): IoU and full coverage after padding.
Baseline: the INSID3 box itself against the same amodal box.

    python amodal_from_insid3.py --data <prep data> --insid3-masks <box_test out>/masks --shots 5 --head best.pt --out out/
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from box_test import box_iou, box_of

T = 512


def cover(a, b):
    """Fraction of box b inside box a."""
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((b[2] - b[0]) * (b[3] - b[1]))


def pad_box(b, f):
    if b is None:
        return None
    cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * f, (b[3] - b[1]) * f
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def union(*bs):
    bs = [b for b in bs if b is not None]
    if not bs:
        return None
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def big_components(m, frac=0.2):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sz = ndimage.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sz >= frac * sz.max())[0])


def gated(m, prompt):
    lab, n = ndimage.label(m)
    if n == 0 or not prompt.any():
        return big_components(m)
    hit = np.unique(lab[ndimage.binary_dilation(prompt, iterations=6) & (lab > 0)])
    return np.isin(lab, hit) if len(hit) else big_components(m)


def crop_geom(box, pad):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    n = int(round(max(box[2] - box[0], box[3] - box[1], 16) * pad))
    return int(round(cx - n / 2)), int(round(cy - n / 2)), n


def to_crop(arr, ax, ay, n, resample):
    """Frame array [H,W(,3)] -> the n x n crop at (ax, ay) (zeros outside the frame) -> T x T."""
    H, W = arr.shape[:2]
    canvas = np.zeros((n, n) + arr.shape[2:], arr.dtype)
    sx0, sy0, sx1, sy1 = max(0, ax), max(0, ay), min(W, ax + n), min(H, ay + n)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - ay:sy1 - ay, sx0 - ax:sx1 - ax] = arr[sy0:sy1, sx0:sx1]
    return np.asarray(Image.fromarray(canvas).resize((T, T), resample))


def crop_box_to_frame(b, ax, ay, n, W, H):
    if b is None:
        return None
    s = n / T
    x0, y0, x1, y1 = ax + b[0] * s, ay + b[1] * s, ax + b[2] * s, ay + b[3] * s
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--insid3-masks", required=True)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--head", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-vis", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from sight_of_hand.amodal_net.model import AmodalMaskNet
    torch.set_grad_enabled(False)
    d, im_dir, out = Path(a.data), Path(a.insid3_masks), Path(a.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    net = AmodalMaskNet(T=T).cuda().eval()
    ck = torch.load(a.head, map_location="cuda", weights_only=False)
    sd = ck["head"] if "head" in ck else ck.get("model", ck)
    net.head.load_state_dict({k[len("head."):] if k.startswith("head.") else k: v for k, v in sd.items()})
    qs = pd.read_parquet(d / "queries.parquet")
    if a.limit:
        qs = qs.head(a.limit)
    mask = lambda p: np.asarray(Image.open(p)) > 127  # noqa: E731

    jobs = []  # (query row, crop name, ax, ay, n, image crop, insid3 masks in crop)
    rows, t0 = [], time.time()

    def run(batch):
        x = torch.from_numpy(np.stack([j["x"] for j in batch])).permute(0, 3, 1, 2).float().cuda() / 255.0
        prob = net.predict_masks(x).float().cpu().numpy()  # [B,4,T,T]
        for j, pr in zip(batch, prob):
            q, (ax, ay, n), (H, W) = j["q"], j["geo"], j["HW"]
            base = {"key": q.key, "crop": j["crop"], "grasp_obj": q.grasp_obj, "occ_bin": q.occ_bin, "side": q.side,
                    "hand_hidden": q.hand_hidden, "crop_side": n}
            for c, part in ((0, "hand"), (1, "obj")):
                m = pr[c] > 0.5
                gta = j["gt_am"][part]
                r = dict(base, part=part)
                for rule, mm in (("raw", big_components(m)), ("gated", gated(m, j["ins_crop"][part]))):
                    b = crop_box_to_frame(box_of(mm), ax, ay, n, W, H)
                    r[f"{rule}_iou"] = box_iou(b, gta)
                    r[f"{rule}_cov10"] = cover(b, gta) >= 0.95
                    r[f"{rule}_cov12"] = cover(pad_box(b, 1.2), gta) >= 0.95
                    r[f"{rule}_box"] = b
                ib = j["ins_box"][part]
                r.update(ins_iou=box_iou(ib, gta), ins_cov12=cover(pad_box(ib, 1.2), gta) >= 0.95,
                         ins_cov15=cover(pad_box(ib, 1.5), gta) >= 0.95, gt_amodal_box=gta)
                rows.append(r)
            if j["vis"]:
                im = j["x"].astype(np.float32)
                for c, col in ((0, (255, 60, 60)), (1, (60, 120, 255))):
                    mm = pr[c] > 0.5
                    im[mm] = im[mm] * 0.55 + np.array(col) * 0.45
                Image.fromarray(np.concatenate([j["x"], im.astype(np.uint8)], 1)).resize((768, 384)).save(
                    out / "vis" / f"{j['crop']}_{q.key[-30:]}.jpg", quality=85)

    batch, nvis = [], 0
    for i, q in enumerate(qs.itertuples()):
        img = np.asarray(Image.open(d / "queries" / f"{q.key}.jpg").convert("RGB"))
        H, W = img.shape[:2]
        gt_am = {p: box_of(mask(d / "queries" / f"{q.key}_{p}_amodal.png")) for p in ("hand", "obj")}
        ins = {p: big_components(mask(im_dir / f"{q.key}_{p}_k{a.shots}.png")) for p in ("hand", "obj")}
        ins_box = {p: box_of(ins[p]) for p in ("hand", "obj")}
        crops = {"gt": (union(*gt_am.values()), 1.2), "ins12": (union(*ins_box.values()), 1.2),
                 "ins15": (union(*ins_box.values()), 1.5)}
        vis = nvis < a.n_vis and i % max(1, len(qs) // a.n_vis) == 0
        nvis += vis
        for name, (ub, pad) in crops.items():
            if ub is None:
                continue
            ax, ay, n = crop_geom(ub, pad)
            batch.append({"q": q, "crop": name, "geo": (ax, ay, n), "HW": (H, W), "gt_am": gt_am, "ins_box": ins_box,
                          "x": to_crop(img, ax, ay, n, Image.BILINEAR),
                          "ins_crop": {p: to_crop(ins[p].astype(np.uint8) * 255, ax, ay, n, Image.NEAREST) > 127
                                       for p in ("hand", "obj")},
                          "vis": vis})
            if len(batch) == a.batch:
                run(batch)
                batch = []
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(qs)} frames, {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    if batch:
        run(batch)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    order = ["0-10", "10-30", "30-60", ">60"]
    cols = ["ins_iou", "raw_iou", "gated_iou", "ins_cov15", "gated_cov10", "gated_cov12"]
    print(df.groupby(["part", "crop"])[cols].mean().round(3).to_string(), flush=True)
    print(df[df.crop == "ins15"].groupby(["part", "occ_bin"])[cols].mean().round(3).reindex(order, level=1).to_string())


if __name__ == "__main__":
    main()
