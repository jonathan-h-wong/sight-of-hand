"""INSID3 masks for the training frames of the prompted amodal head (GPU), so it trains on real INSID3 prompts.

Same setting as the box test: INSID3 (pinned repo), DINOv3 ViT-L at 1024 px, the box test's 5 references per class
(DexYCB s0 train frames; those frames are skipped here), classes = 'hand' and the frame's grasped object. Reference
features are computed once per class and reused (stock INSID3 re-encodes them on every call); a self-check on the
first --check frames compares against the stock path and reports mask IoU.

Per frame writes <out>/<key>_ins.png (RGB uint8: R = hand mask, G = object mask, 0/255) next to the frame's .jpg/.png
from prep_prompted_train.py.

    python insid3_train_masks.py --frames /workspace/pa/train --refs /workspace/data --insid3 ... --dinov3 ... \\
        --weights ...pth [--shots 5] [--check 8]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="prep_prompted_train.py output (index.parquet, <key>.jpg)")
    ap.add_argument("--refs", required=True, help="prep_box_test.py output (refs.parquet, refs/)")
    ap.add_argument("--insid3", required=True)
    ap.add_argument("--dinov3", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--image-size", type=int, default=1024)
    ap.add_argument("--check", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    sys.path.insert(0, a.insid3)
    from models.insid3 import INSID3
    torch.set_grad_enabled(False)
    fr, rd = Path(a.frames), Path(a.refs)
    enc = torch.hub.load(a.dinov3, "dinov3_vitl16", source="local", weights=a.weights)
    model = INSID3(encoder=enc, image_size=a.image_size, resize_to_orig_size=True, device=a.device).to(a.device).eval()
    refs = pd.read_parquet(rd / "refs.parquet")
    idx = pd.concat([pd.read_parquet(f) for f in sorted(fr.glob("index*.parquet"))]).drop_duplicates("key")
    idx = idx[~idx.key.isin(set(refs.key))]
    idx = idx.sort_values(["grasp_obj", "key"])  # frames of one class together (reference cache)
    todo = [k for k in idx.key if not (fr / f"{k}_ins.png").exists()]
    print(f"{len(idx)} frames, {len(todo)} to do, device {torch.cuda.get_device_name() if a.device == 'cuda' else a.device}", flush=True)

    # reference tensors per class, and their features once
    orig_extract = model._extract_features
    ref_t, ref_feat = {}, {}

    def ref_tensors(cls):
        if cls not in ref_t:
            for c in [c for c in ref_t if c != "hand"]:  # many classes (M2: one per object): keep hand + current
                ref_t.pop(c)
                ref_feat.pop(c)
            from utils.data import load_image, load_mask
            r = refs[refs.cls == cls].sort_values("shot").head(a.shots)
            part = "hand" if cls == "hand" else "obj"
            ims = torch.cat([load_image(Image.open(rd / "refs" / f"{k}.jpg").convert("RGB"), model._transform, a.device)[0]
                             for k in r.key])
            ms = torch.cat([load_mask(Image.open(rd / "refs" / f"{k}_{part}.png"), a.image_size, a.device) for k in r.key])
            ref_t[cls] = (ims, ms)
            ref_feat[cls] = orig_extract(ims.unsqueeze(0))  # [1,S,C,h,w]
        return ref_t[cls]

    state = {"cls": None}

    def cached_extract(imgs):  # imgs [1, S+1, C, H, W]: the S reference rows come from the cache
        S = imgs.shape[1] - 1
        if state["cls"] is None:
            return orig_extract(imgs)
        tgt = orig_extract(imgs[:, S:])
        return torch.cat([ref_feat[state["cls"]], tgt], 1)

    model._extract_features = cached_extract

    def segment(img, cls, cached=True):
        from utils.data import load_image
        ims, ms = ref_tensors(cls)
        tgt, model._orig_tgt_size = load_image(img, model._transform, a.device)
        state["cls"] = cls if cached else None
        pm = model.predict_mask(ims, ms, tgt)
        state["cls"] = None
        return (pm.cpu().numpy() if hasattr(pm, "cpu") else np.asarray(pm)).astype(bool)

    # self-check: cached reference features vs the stock path
    ious = []
    for k in todo[:a.check]:
        img = Image.open(fr / f"{k}.jpg").convert("RGB")
        cls = idx.set_index("key").at[k, "grasp_obj"]
        for c in ("hand", cls):
            m1, m2 = segment(img, c, True), segment(img, c, False)
            u = (m1 | m2).sum()
            ious.append((m1 & m2).sum() / u if u else 1.0)  # both empty: agree
            print(f"  check {c}: cached {int(m1.sum())} px, stock {int(m2.sum())} px", flush=True)
    if ious:
        print(f"self-check cached vs stock: mask IoU mean {np.mean(ious):.4f} min {np.min(ious):.4f}", flush=True)

    g = idx.set_index("key")
    t0 = time.time()
    for i, k in enumerate(todo):
        img = Image.open(fr / f"{k}.jpg").convert("RGB")
        mh, mo = segment(img, "hand"), segment(img, g.at[k, "grasp_obj"])
        rgb = np.zeros(mh.shape + (3,), np.uint8)
        rgb[..., 0], rgb[..., 1] = mh * 255, mo * 255
        Image.fromarray(rgb).save(fr / f"{k}_ins.png")
        if (i + 1) % 200 == 0:
            el = time.time() - t0
            print(f"{i + 1}/{len(todo)} frames, {el / (i + 1):.2f} s/frame, ETA {(len(todo) - i - 1) * el / (i + 1) / 60:.0f} min",
                  flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
