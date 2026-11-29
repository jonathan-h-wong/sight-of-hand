"""Amodal mask maps for the C1 crops from the pretrained, frozen amodal mask model (GPU).

Per kept frame (the C1 crop encodings' keys, train or val):
  input   the model's native framing (sight_of_hand.amodal_net, build_amodal_dataset.py): the unmasked colour frame,
          square crop centred on the union box of the GT amodal hand + object masks, side 1.2x the box (pixels outside
          the frame black), resized to 512 -> 4 sigmoid maps at 512^2 (amodal hand, amodal object, modal hand, modal
          object). Oracle box, like the C1 crops.
  warp    each map into each part's C1 crop pixels (the crop's K' R K^-1 homography back to the frame, then into the
          model crop), bilinear; and the GT masks (s3://xray-hands/masks/amodal_v1/dexycb) the same way
  writes  <out>/<part>/<split>/renders_cond/<key>/view00_mask.png (predicted) and view00_mask_gt.png (GT), RGBA uint8
          = the 4 channels in that order; tarring <out>/<part> puts them next to the crop's view00.png
  quality per frame, in the model crop: amodal IoU (p > 0.5) per part, and recall of the GT hidden region
          (amodal and not modal), for the train vs val gap (the model trained on s0 train at stride 5, no fold out)

    python gen_amodal_masks.py --split val --head best.pt --out /workspace/am [--shard 0/2] [--limit N]
"""
import argparse
import io
import json
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.amodal import store  # noqa: E402
from sight_of_hand.amodal.raycast import unpack  # noqa: E402
from sight_of_hand.b0 import crop as C  # noqa: E402

BUCKET = "xray-hands"
T = 512


def crop_geo(s3, part, split):
    pre = f"train/b0_dexycb_s0_v1/encoded_crop_{part}/"
    keys = [o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET, Prefix=pre + f"crop_geo_{split}")["Contents"]]
    return pd.concat([pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=k)["Body"].read())) for k in keys]
                     ).drop_duplicates("key").set_index("key")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head", required=True, help="amodal_net checkpoint (head weights)")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    import boto3
    import torch
    import torch.nn.functional as F
    from sight_of_hand.amodal_net.model import AmodalMaskNet
    torch.set_grad_enabled(False)
    s3 = boto3.client("s3")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx.set_index("key")
    geos = {p: crop_geo(s3, p, a.split) for p in ("hand", "obj")}
    keys = sorted(set(geos["hand"].index) & set(geos["obj"].index))
    si, sn = map(int, a.shard.split("/"))
    keys = keys[si::sn][: a.limit or None]
    sidx = store.read_index("dexycb")
    sidx = sidx.assign(serial=sidx.cam.astype(str)).set_index(["seq", "serial", "frame"])
    print(f"{a.split} shard {a.shard}: {len(keys)} frames", flush=True)

    net = AmodalMaskNet(T=T).cuda().eval()
    ck = torch.load(a.head, map_location="cuda", weights_only=False)
    sd = ck["head"] if "head" in ck else ck.get("model", ck)
    sd = {k[len("head."):] if k.startswith("head.") else k: v for k, v in sd.items()}
    net.head.load_state_dict(sd)
    print("amodal head loaded:", {k: ck[k] for k in ck if k not in ("head", "model", "opt", "optimizer")} if isinstance(ck, dict) else "", flush=True)

    rows = idx.loc[keys]
    first6 = set(keys[:6])
    out = Path(a.out)
    npz_cache = {}

    def gt_masks(r):
        sk = (r.seq, str(r.serial), int(r.frame))
        srow = sidx.loc[sk]
        ck_ = (r.seq, str(r.serial))
        if ck_ not in npz_cache:
            npz_cache[ck_] = store.read_npz("dexycb", srow, boto3.client("s3"))
        z = npz_cache[ck_]
        W = int(srow.W)
        return np.stack([unpack(z[n][int(srow.row)], W) for n in store.NAMES]).astype(np.float32)  # [4,H,W]

    def prep(key, f):
        r = rows.loc[key]
        z = np.load(io.BytesIO(f["npz"]))
        img = np.asarray(Image.open(io.BytesIO(f["jpg"])).convert("RGB"))
        H, W = img.shape[:2]
        try:
            gm = gt_masks(r)
        except Exception as e:  # no store row: frame left without masks (the dataset then gives zeros)
            print(f"[no GT masks] {key}: {e!r}"[:200], flush=True)
            return None
        u = gm[0].astype(bool) | gm[1].astype(bool)
        if not u.any():
            return None
        ys, xs = np.nonzero(u)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        n = int(round(max(x1 - x0, y1 - y0, 16) * 1.2))
        ax, ay = int(round(cx - n / 2)), int(round(cy - n / 2))
        canvas = np.zeros((n, n, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(0, ax), max(0, ay), min(W, ax + n), min(H, ay + n)
        canvas[sy0 - ay:sy1 - ay, sx0 - ax:sx1 - ax] = img[sy0:sy1, sx0:sx1]
        x = np.asarray(Image.fromarray(canvas).resize((T, T), Image.BILINEAR), np.float32) / 255.0
        return {"key": key, "x": x, "gm": gm, "K": z["K"].astype(np.float64), "box": (ax, ay, n), "HW": (H, W),
                "img": img if key in first6 else None}

    def frames():
        for sh, ks in rows.groupby("shard").apply(lambda g: list(g.index)).items():
            body = io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/shards/{sh}")["Body"].read())
            mem = {}
            with tarfile.open(fileobj=body) as tf:
                for m in tf:
                    k, ext = m.name.rsplit(".", 1)
                    if k in ks and ext in ("jpg", "npz"):
                        mem.setdefault(k, {})[ext] = tf.extractfile(m).read()
            with ThreadPoolExecutor(a.workers) as ex:
                for p in ex.map(lambda kv: prep(*kv), mem.items()):
                    if p is not None:
                        yield p
            npz_cache.clear()

    v = torch.arange(T, device="cuda", dtype=torch.float64)
    vv, uu = torch.meshgrid(v, v, indexing="ij")
    pix = torch.stack([uu.ravel(), vv.ravel(), torch.ones_like(uu.ravel())])  # crop pixel centres [3, T*T]
    saver = ThreadPoolExecutor(8)

    def save(path, arr):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, "RGBA").save(path)

    qual, t0, done = [], time.time(), 0
    batch = []

    def flush(batch):
        x = torch.from_numpy(np.stack([b["x"] for b in batch])).permute(0, 3, 1, 2).cuda()
        prob = net.predict_masks(x).float()  # [B,4,T,T]
        for b, pr in zip(batch, prob):
            H, W = b["HW"]
            ax, ay, n = b["box"]
            gm = torch.from_numpy(b["gm"]).cuda()
            # quality in the model crop: GT resampled into it
            gxy = torch.stack([(uu.float() + 0.5) / T * n + ax, (vv.float() + 0.5) / T * n + ay], -1)  # frame px
            gcrop = F.grid_sample(gm[None], torch.stack([gxy[..., 0] / W * 2 - 1, gxy[..., 1] / H * 2 - 1], -1)[None]
                                  .float(), mode="nearest", align_corners=False)[0] > 0.5
            pb = pr > 0.5
            q = {"key": b["key"], "split": a.split}
            for c, nm in ((0, "hand"), (1, "obj")):
                gtA, gtM = gcrop[c], gcrop[c + 2]
                q[f"{nm}_amodal_iou"] = float((pb[c] & gtA).sum() / max(int((pb[c] | gtA).sum()), 1))
                hid = gtA & ~gtM
                q[f"{nm}_hidden_px"] = int(hid.sum())
                q[f"{nm}_hidden_recall"] = float((pb[c] & hid).sum() / max(int(hid.sum()), 1)) if hid.any() else np.nan
            qual.append(q)
            for part in ("hand", "obj"):
                geo = C.from_record(geos[part].loc[b["key"]].to_dict())
                Hinv = torch.from_numpy(np.linalg.inv(C.homography(b["K"], geo))).cuda()
                s = Hinv @ pix
                fu, fv = (s[0] / s[2]).view(T, T), (s[1] / s[2]).view(T, T)  # frame pixel of each C1 crop pixel
                g_model = torch.stack([(fu - ax + 0.5) / n * 2 - 1, (fv - ay + 0.5) / n * 2 - 1], -1)[None].float()
                g_frame = torch.stack([(fu + 0.5) / W * 2 - 1, (fv + 0.5) / H * 2 - 1], -1)[None].float()
                mp = F.grid_sample(pr[None], g_model, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
                mg = F.grid_sample(gm[None], g_frame, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
                d = out / part / a.split / "renders_cond" / b["key"]
                to8 = lambda t: (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()  # noqa: E731
                saver.submit(save, d / "view00_mask.png", to8(mp))
                saver.submit(save, d / "view00_mask_gt.png", to8(mg))
                if b.get("img") is not None:  # sanity overlay: C1 crop | predicted amodal | GT amodal (hand red, object blue)
                    im = C.crop_image(b["img"], b["K"], geo).astype(np.float32)
                    def tint(m):
                        m = m.cpu().numpy()
                        o = im * 0.45
                        o[..., 0] += 140 * m[0]
                        o[..., 2] += 140 * m[1]
                        return np.clip(o, 0, 255).astype(np.uint8)
                    (out / "overlays").mkdir(parents=True, exist_ok=True)
                    Image.fromarray(np.concatenate([im.astype(np.uint8), tint(mp), tint(mg)], 1)).resize((768, 256)).save(
                        out / "overlays" / f"{a.split}_{part}_{b['key'][-28:]}.jpg", quality=85)

    for p in frames():
        batch.append(p)
        if len(batch) == a.batch:
            flush(batch)
            done += len(batch)
            batch = []
            if done % 400 < a.batch:
                print(f"{done}/{len(keys)} frames, {time.time() - t0:.0f}s", flush=True)
    if batch:
        flush(batch)
        done += len(batch)
    saver.shutdown(wait=True)
    q = pd.DataFrame(qual)
    q.to_parquet(out / f"quality_{a.split}_{a.shard.replace('/', 'of')}.parquet")
    summ = {"split": a.split, "shard": a.shard, "frames": done, "seconds": time.time() - t0,
            **{c: float(q[c].mean()) for c in q.columns if c.endswith(("_iou", "_recall"))}}
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
