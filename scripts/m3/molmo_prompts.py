"""Molmo3 prompt masks for the prompted amodal head (GPU): the deployed prompts, on training or evaluation frames.

Per frame: hand = "Segment the <side> hand."; object = "Segment the object that the <side> hand is holding.", or, when
that comes back empty, "Segment the <object name>." (the rule scored in docs/m3_molmo_check.md).

  --layout train    tars of prep_prompted_train.py / prep_prompted_m3.py frames (index*.parquet, <key>.jpg) on S3;
                    per input tar writes <out-prefix>/<tar name> holding <key>_ins.png (R = hand, G = object, 0/255),
                    the file train_prompted.py's TrainSet reads. Resumable per tar.
  --layout boxtest  a box-test directory (queries.parquet, queries/<key>.jpg; prep_box_test.py / prep_head_check.py);
                    writes <out>/<key>_{hand,obj}_k5.png, the names load_val reads with --shots 5.

    python molmo_prompts.py --model M --layout train --tars s3://b/p/a.tar,s3://b/p/b.tar --out-prefix work/m3/mp_v1
    python molmo_prompts.py --model M --layout boxtest --data /workspace/val --out /workspace/val_molmo
"""
import argparse
import io
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "molmo3"))
from molmo3_seg import NAMES  # noqa: E402
from molmo_check import obj_name  # noqa: E402


def name_of(row):
    n = getattr(row, "molmo_name", None)
    if isinstance(n, str) and n:
        return n
    g = row.grasp_obj
    return obj_name(g) if ":" in g else NAMES.get(g, g.split("_", 1)[-1].replace("_", " "))


class Molmo:
    def __init__(self, path, batch, max_crops=8):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        torch.set_grad_enabled(False)
        self.torch, self.batch = torch, batch
        self.proc = AutoProcessor.from_pretrained(path, max_crops=max_crops)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="auto").eval()

    def _gen(self, items):
        imgs = [im for im, _ in items]
        chats = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": t}]}]
                 for im, t in items]
        inp = self.proc.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True,
                                            return_tensors="pt", processor_kwargs={"padding": True}).to(self.model.device)
        gen = self.model.generate(**inp, max_new_tokens=48, do_sample=False, return_dict_in_generate=True)
        ids = gen.sequences[:, inp["input_ids"].shape[1]:]
        els = self.proc.post_process_grounding(ids, gen.grounding, inp,
                                               target_sizes=[[(im.height, im.width)] for im in imgs])
        out = []
        for i, im in enumerate(imgs):
            m = np.zeros((im.height, im.width), bool)
            for e in els[i]:
                if e["type"] == "segmentation":
                    for x in e["masks"]:
                        m |= x.cpu().numpy().astype(bool)
            out.append(m)
        return out

    def masks(self, items):
        """items: [(PIL image, prompt)] -> [bool mask], batched; one-at-a-time on OOM."""
        out = []
        for s in range(0, len(items), self.batch):
            b = items[s:s + self.batch]
            try:
                out += self._gen(b)
            except self.torch.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                out += [self._gen([x])[0] for x in b]
        return out


def run_frames(mm, idx, img_path, chunk=64):
    """idx rows (key, side, grasp_obj[, molmo_name]) -> {key: (hand mask, object mask)}, in chunks of frames."""
    res = {}
    rows = list(idx.itertuples())
    for c in range(0, len(rows), chunk):
        part = rows[c:c + chunk]
        imgs = {r.key: Image.open(img_path(r.key)).convert("RGB") for r in part}
        hand = mm.masks([(imgs[r.key], f"Segment the {r.side} hand.") for r in part])
        obj = mm.masks([(imgs[r.key], f"Segment the object that the {r.side} hand is holding.") for r in part])
        miss = [i for i, m in enumerate(obj) if not m.any()]
        if miss:
            for i, m in zip(miss, mm.masks([(imgs[part[i].key], f"Segment the {name_of(part[i])}.") for i in miss])):
                obj[i] = m
        for r, h, o in zip(part, hand, obj):
            res[r.key] = (h, o)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layout", choices=["train", "boxtest"], required=True)
    ap.add_argument("--tars", default="", help="train: comma-separated s3:// tar URLs")
    ap.add_argument("--out-prefix", default="", help="train: S3 key prefix for the prompt tars")
    ap.add_argument("--data", help="boxtest: box-test directory")
    ap.add_argument("--out", help="boxtest: output directory")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    mm = Molmo(a.model, a.batch)
    if a.layout == "boxtest":
        d, out = Path(a.data), Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        q = pd.read_parquet(d / "queries.parquet")
        q = q[[not (out / f"{k}_obj_k5.png").exists() for k in q.key]]
        t0 = time.time()
        for c in range(0, len(q), 256):
            for k, (h, o) in run_frames(mm, q.iloc[c:c + 256], lambda k: d / "queries" / f"{k}.jpg").items():
                Image.fromarray(h.astype(np.uint8) * 255).save(out / f"{k}_hand_k5.png")
                Image.fromarray(o.astype(np.uint8) * 255).save(out / f"{k}_obj_k5.png")
            print(f"{min(c + 256, len(q))}/{len(q)} frames, {time.time() - t0:.0f}s", flush=True)
        return
    import boto3
    s3 = boto3.client("s3")
    for url in [u for u in a.tars.split(",") if u]:
        bucket, key = url[5:].split("/", 1)
        name = key.rsplit("/", 1)[1]
        dst = f"{a.out_prefix}/{name}"
        try:
            s3.head_object(Bucket=bucket, Key=dst)
            print(f"{name}: done already", flush=True)
            continue
        except Exception:
            pass
        t0 = time.time()
        with tempfile.TemporaryDirectory(dir="/workspace") as td:
            td = Path(td)
            s3.download_file(bucket, key, str(td / "in.tar"))
            with tarfile.open(td / "in.tar") as tf:
                tf.extractall(td / "f", filter="data")
            (td / "in.tar").unlink()
            f = td / "f"
            idx = pd.concat([pd.read_parquet(p) for p in f.glob("index*.parquet")]).drop_duplicates("key")
            idx = idx[[(f / f"{k}.jpg").exists() for k in idx.key]]
            res = run_frames(mm, idx, lambda k: f / f"{k}.jpg")
            with tarfile.open(td / "out.tar", "w") as tout:
                for k, (h, o) in res.items():
                    b = io.BytesIO()
                    Image.fromarray(np.stack([h, o, np.zeros_like(h)], -1).astype(np.uint8) * 255).save(b, "PNG")
                    ti = tarfile.TarInfo(f"{k}_ins.png")
                    ti.size = b.getbuffer().nbytes
                    b.seek(0)
                    tout.addfile(ti, b)
            s3.upload_file(str(td / "out.tar"), bucket, dst)
        print(f"{name}: {len(res)} frames, {time.time() - t0:.0f}s ({(time.time() - t0) / max(len(res), 1):.2f} s/frame)",
              flush=True)


if __name__ == "__main__":
    main()
