"""Molmo3 zero-shot on the M3 deployed-box check frames (prep_head_check.py output), GPU.

Prompts per query frame (side = the target hand, the person's own left / right):
  masks   hand_any       "Segment the hand."
          hand_side      "Segment the <side> hand."
          hand_amodal    "Segment the entire <side> hand, including any part hidden behind the object."
          obj_name       "Segment the <object name>."
          obj_held       "Segment the object that the hand is holding."
          obj_held_side  "Segment the object that the <side> hand is holding."
          obj_amodal     "Segment the entire <object name>, including any part hidden behind the hand."
  points  pts_tips       "Point to the fingertips of the <side> hand, including fingertips hidden behind the object."
          pts_palm       "Point to the center of the palm of the <side> hand."
Writes <out>/masks/<key>_<mode>.png (0/255, all masks Molmo3 puts on the image OR-ed) and <out>/rows.parquet (answer
text, points, seconds per prompt in its batch); resumes from the masks / rows already written.

--latency N: afterwards, N frames at batch 1 (single-frame latency, CUDA-synchronized): hand_side, obj_held_side, and
both in one prompt ("Segment the <side> hand and the object it is holding."), to <out>/latency.parquet.

    python molmo_check.py --data /workspace/data --model /workspace/Molmo3-8B --out out/ [--latency 40]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "molmo3"))
from molmo3_seg import NAMES  # noqa: E402  (YCB category -> plain name)

ARCTIC = {"capsulemachine": "capsule machine", "espressomachine": "espresso machine", "ketchup": "ketchup bottle",
          "waffleiron": "waffle iron", "phone": "phone", "mixer": "hand mixer"}
MASK_MODES = ["hand_any", "hand_side", "hand_amodal", "obj_name", "obj_held", "obj_held_side", "obj_amodal"]
POINT_MODES = ["pts_tips", "pts_palm"]


def obj_name(cls):
    ds, o = cls.split(":", 1)
    if ds == "ho3d":
        return NAMES.get(o, o.split("_", 1)[-1].replace("_", " "))
    if ds == "arctic":
        return ARCTIC.get(o, o)
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", o).lower()  # HOI4D category: ToyCar -> toy car


def prompt(mode, side, name):
    return {"hand_any": "Segment the hand.",
            "hand_side": f"Segment the {side} hand.",
            "hand_amodal": f"Segment the entire {side} hand, including any part hidden behind the object.",
            "obj_name": f"Segment the {name}.",
            "obj_held": "Segment the object that the hand is holding.",
            "obj_held_side": f"Segment the object that the {side} hand is holding.",
            "obj_amodal": f"Segment the entire {name}, including any part hidden behind the hand.",
            "pts_tips": f"Point to the fingertips of the {side} hand, including fingertips hidden behind the object.",
            "pts_palm": f"Point to the center of the palm of the {side} hand.",
            "both_side": f"Segment the {side} hand and the object it is holding."}[mode]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--modes", default=",".join(MASK_MODES + POINT_MODES))
    ap.add_argument("--max-crops", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--latency", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.set_grad_enabled(False)
    d, out = Path(a.data), Path(a.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model, max_crops=a.max_crops)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto").eval()
    qs = pd.read_parquet(d / "queries.parquet")
    if a.limit:
        qs = qs.head(a.limit)
    info = {q.key: (q.side, obj_name(q.grasp_obj)) for q in qs.itertuples()}
    rows_f = out / "rows.parquet"
    rows = pd.read_parquet(rows_f).to_dict("records") if rows_f.exists() else []
    done = {(r["key"], r["mode"]) for r in rows}
    modes = a.modes.split(",")
    jobs = [(k, m) for m in modes for k in qs.key if (k, m) not in done]
    print(f"{len(qs)} queries, {len(jobs)} prompts to run on {torch.cuda.get_device_name()}", flush=True)
    img_cache = {}

    def img_of(key):
        if key not in img_cache:
            if len(img_cache) > 64:
                img_cache.clear()
            img_cache[key] = Image.open(d / "queries" / f"{key}.jpg").convert("RGB")
        return img_cache[key]

    def generate(batch):
        imgs = [img_of(k) for k, _ in batch]
        chats = [[{"role": "user", "content": [{"type": "image", "image": im},
                                               {"type": "text", "text": prompt(m, *info[k])}]}]
                 for im, (k, m) in zip(imgs, batch)]
        inputs = proc.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt", processor_kwargs={"padding": True}).to(model.device)
        gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, return_dict_in_generate=True)
        ids = gen.sequences[:, inputs["input_ids"].shape[1]:]
        els = proc.post_process_grounding(ids, gen.grounding, inputs, target_sizes=[[(im.height, im.width)] for im in imgs])
        res = []
        for i, im in enumerate(imgs):
            pm, pts = np.zeros((im.height, im.width), bool), []
            for e in els[i]:
                if e["type"] == "segmentation":
                    for m in e["masks"]:
                        pm |= m.cpu().numpy().astype(bool)
                elif e["type"] in ("points", "points_3d", "points_normal"):
                    pts += [tuple(map(float, p[:2])) for p in e["points"].tolist()]
            res.append((proc.decode(ids[i], skip_special_tokens=True), pm, pts))
        return res

    t0 = time.time()
    for s in range(0, len(jobs), a.batch):
        b = jobs[s:s + a.batch]
        ts = time.time()
        try:
            res = generate(b)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            res = [generate([j])[0] for j in b]
        dt = (time.time() - ts) / len(b)
        for (k, m), (txt, pm, pts) in zip(b, res):
            if m in MASK_MODES or m == "both_side":
                Image.fromarray(pm.astype(np.uint8) * 255).save(out / "masks" / f"{k}_{m}.png")
            rows.append({"key": k, "mode": m, "text": txt, "pred_px": int(pm.sum()), "n_points": len(pts),
                         "points": json.dumps([[round(x, 1), round(y, 1)] for x, y in pts]), "seconds": dt})
        if (s // a.batch) % 25 == 0 or s + a.batch >= len(jobs):
            pd.DataFrame(rows).to_parquet(rows_f)
            n = s + len(b)
            print(f"{n}/{len(jobs)} prompts, {time.time() - t0:.0f}s, {(time.time() - t0) / n:.2f} s/prompt; "
                  f"last {b[-1][1]}: {json.dumps(rows[-1]['text'])[:100]}", flush=True)
    pd.DataFrame(rows).to_parquet(rows_f)

    if a.latency:
        lat = []
        keys = list(qs.key[:: max(1, len(qs) // a.latency)][:a.latency])
        for w in keys[:3]:  # warm-up
            generate([(w, "hand_side")])
        for k in keys:
            for m in ("hand_side", "obj_held_side", "both_side"):
                torch.cuda.synchronize()
                ts = time.time()
                txt, pm, _ = generate([(k, m)])[0]
                torch.cuda.synchronize()
                lat.append({"key": k, "mode": m, "seconds": time.time() - ts, "pred_px": int(pm.sum()), "text": txt})
                if m == "both_side":
                    Image.fromarray(pm.astype(np.uint8) * 255).save(out / "masks" / f"{k}_{m}.png")
        lat = pd.DataFrame(lat)
        lat.to_parquet(out / "latency.parquet")
        print("batch-1 latency (s):\n" + lat.groupby("mode").seconds.describe(percentiles=[.5, .9]).round(3).to_string(),
              flush=True)


if __name__ == "__main__":
    main()
