"""Deployed 2D boxes on the M2 synthetic frames: the prompted amodal head (a train_prompted.py checkpoint) on each
frame with its INSID3 prompts (prep_prompted_m2.py + insid3_m2.sh parts), probability 0.3, largest components, as at
test time on real images. These replace make_boxes_m2.py's GT + jitter boxes: stage 1 / 2 train on the crops the
deployed head gives (pad 1.5 at encode), not on GT boxes.

Writes <out>/boxes_{hand,obj}_<split>.parquet (key, box, box_src) for encode_b0.py --crop-boxes, meta_<split>.parquet
(key, box_hand, box_obj, gt_box_hand, gt_box_obj, box_src_hand, box_src_obj) for train_pair.py --meta, and
stats_<split>.json (box IoU and 1.5x-pad coverage against the GT amodal boxes). Frames where the head gives no box
for a part are left out (of that part's table and of meta).

    python predict_boxes_m2.py --frames /workspace/pa/train --ckpt ckpt.pt --split train --out boxes/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[0] / "insid3"))
from amodal_from_insid3 import big_components, cover, pad_box  # noqa: E402
from box_test import box_iou, box_of  # noqa: E402

W_IN, H_IN, W_OUT, H_OUT = 1024, 768, 256, 192  # as train_prompted.py
THR = 0.3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="extracted prompted parts: <key>.jpg, .png (4 ch), _ins.png")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--src", default="head_m2v2")
    ap.add_argument("--limit", type=int, default=0, help="first N frames only (smoke test)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import cv2
    import torch
    from torch.utils.data import DataLoader, Dataset
    from sight_of_hand.amodal_net.prompted import PromptedAmodalNet

    root = Path(a.frames)
    keys = sorted(p.name[:-8] for p in root.glob("*_ins.png"))
    if a.limit:
        keys = keys[:a.limit]
    print(f"{a.split}: {len(keys)} prompted frames", flush=True)

    class DS(Dataset):
        def __len__(self):
            return len(keys)

        def __getitem__(self, i):
            k = keys[i]
            img = np.asarray(Image.open(root / f"{k}.jpg").convert("RGB"))
            ins = np.asarray(Image.open(root / f"{k}_ins.png"))[..., :2] > 127
            am = np.asarray(Image.open(root / f"{k}.png")) > 127
            x = torch.from_numpy(cv2.resize(img, (W_IN, H_IN))).permute(2, 0, 1)
            p = torch.from_numpy(np.clip(np.stack([cv2.resize(big_components(ins[..., c]).astype(np.float32), (W_OUT, H_OUT),
                                                              interpolation=cv2.INTER_AREA) for c in (0, 1)]), 0, 1))
            gt = np.full((2, 4), np.nan)
            for c in (0, 1):
                b = box_of(am[..., c])
                if b is not None:
                    gt[c] = b
            return x, p, torch.tensor(img.shape[:2]), torch.from_numpy(gt), i

    dev = a.device
    model = PromptedAmodalNet().to(dev).eval()
    if dev == "cpu":
        model.float()
    model.head.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=False)["head"])
    rows = []
    dl = DataLoader(DS(), batch_size=a.batch, num_workers=8, pin_memory=True)
    with torch.no_grad():
        for n, (x, p, hw, gt, ii) in enumerate(dl):
            size = tuple(int(v) for v in hw[0])
            assert (hw == hw[0]).all(), "mixed frame sizes in one batch"
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                prob = model.predict(x.to(dev).float() / 255.0, p.to(dev), size=size).float().cpu().numpy()
            for pr, g, i in zip(prob, gt.numpy(), ii.numpy()):
                r = {"key": keys[i]}
                for c, part in ((0, "hand"), (1, "obj")):
                    b = box_of(big_components(pr[c] > THR))
                    gb = None if np.isnan(g[c]).any() else [float(v) for v in g[c]]
                    r[f"box_{part}"] = None if b is None else [float(v) for v in b]
                    r[f"gt_box_{part}"] = gb
                    r[f"iou_{part}"] = box_iou(b, gb) if (b is not None and gb is not None) else np.nan
                    r[f"cov15_{part}"] = bool(cover(pad_box(b, 1.5), gb) >= 0.95) if (b is not None and gb is not None) else False
                rows.append(r)
            if n % 100 == 0:
                print(f"{len(rows)}/{len(keys)}", flush=True)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = {"frames": int(len(df))}
    for part in ("hand", "obj"):
        d = df[df[f"box_{part}"].notna()]
        pd.DataFrame({"key": d.key.values, "box": list(d[f"box_{part}"]), "box_src": a.src}).to_parquet(
            out / f"boxes_{part}_{a.split}.parquet")
        st[part] = {"boxes": int(len(d)), "empty_frac": float(1 - len(d) / max(len(df), 1)),
                    "iou_mean": float(df[f"iou_{part}"].mean()), "iou_median": float(df[f"iou_{part}"].median()),
                    "cov15": float(df[f"cov15_{part}"].mean())}
    m = df[df.box_hand.notna() & df.box_obj.notna() & df.gt_box_hand.notna() & df.gt_box_obj.notna()]
    pd.DataFrame({"key": m.key.values, "box_hand": list(m.box_hand), "box_obj": list(m.box_obj),
                  "gt_box_hand": list(m.gt_box_hand), "gt_box_obj": list(m.gt_box_obj),
                  "box_src_hand": a.src, "box_src_obj": a.src}).to_parquet(out / f"meta_{a.split}.parquet")
    st["meta_rows"] = int(len(m))
    (out / f"stats_{a.split}.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1), flush=True)


if __name__ == "__main__":
    main()
