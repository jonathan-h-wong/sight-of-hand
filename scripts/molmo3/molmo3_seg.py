"""Molmo3 zero-shot segmentation of the hand and the grasped object on the INSID3 box-test queries (GPU).

Same data as scripts/insid3/box_test.py (prep_box_test.py output: 727 DexYCB s0 val frames, the 5 train references
per class), so the masks can be scored against the saved INSID3 masks by scripts/molmo3/compare.py.

Molmo3 has a native segmentation head: a `<seg>` tag in the answer comes with one boolean mask per instance at the
image's resolution. Prompt modes (per query frame and part):

  text        "Segment the hand." / "Segment the <object name>." (object name from the YCB category)
  held        object only, class-agnostic: "Segment the object that the hand is holding."
  img<k>      image prompt, no name, two stages. Molmo3 reads reference images + points as a cross-view
              correspondence task and answers with points, never a mask (checked on CPU with several phrasings), so:
              (1) the class's first k reference frames (the same ones INSID3 gets), each with --n-points points inside
              the reference's GT modal mask, then the query frame: "Point to the corresponding points in the last
              image."; (2) the query frame alone with the points stage 1 put on it: "Segment the object at these
              points." No point on the query (the model often answers "not visible") -> empty mask.
  imgtext<k>  img<k>, stage 2 names the class: "Segment the <name> at these points."

The masks on the query image (image_index = last image) are OR-ed into one prediction. Writes
<out>/masks/<key>_<part>_<mode>.png (0/255) and <out>/rows.parquet (answer text, mask count, seconds); resumes from
the masks already written.

    python molmo3_seg.py --data /workspace/data --model allenai/Molmo3-8B --modes text,held,img1,imgtext1 --out out/
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

NAMES = {"002_master_chef_can": "coffee can", "003_cracker_box": "cracker box", "004_sugar_box": "sugar box",
         "005_tomato_soup_can": "tomato soup can", "006_mustard_bottle": "mustard bottle",
         "007_tuna_fish_can": "tuna fish can", "008_pudding_box": "pudding box", "009_gelatin_box": "gelatin box",
         "010_potted_meat_can": "potted meat can", "011_banana": "banana", "019_pitcher_base": "pitcher",
         "021_bleach_cleanser": "bleach cleanser bottle", "024_bowl": "bowl", "025_mug": "mug",
         "035_power_drill": "power drill", "036_wood_block": "wood block", "037_scissors": "scissors",
         "040_large_marker": "marker", "052_extra_large_clamp": "clamp", "061_foam_brick": "foam brick"}


def name_of(cls):
    return "hand" if cls == "hand" else NAMES.get(cls, cls.split("_", 1)[1].replace("_", " "))


def interior_points(m, n, seed=0):
    """n points well inside mask m: farthest-point sampling over the pixels at least half the max inset deep."""
    dt = ndimage.distance_transform_edt(m)
    ys, xs = np.nonzero(dt >= 0.5 * dt.max())
    if len(xs) == 0:
        return []
    pts = np.stack([xs, ys], 1).astype(np.float64)
    first = int(np.argmax(dt[ys, xs]))  # deepest pixel first
    sel, d = [first], np.linalg.norm(pts - pts[first], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        if d[i] == 0:
            break
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return [(float(pts[i, 0]) + 0.5, float(pts[i, 1]) + 0.5) for i in sel]


def parse_mode(mode):
    for pre in ("imgtext", "img"):
        if mode.startswith(pre):
            return pre, int(mode[len(pre):])
    return mode, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="allenai/Molmo3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--modes", default="text,held,img1,imgtext1")
    ap.add_argument("--max-crops", type=int, default=8, help="processor tiling (8 default, 24 in AI2's evals)")
    ap.add_argument("--n-points", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.set_grad_enabled(False)
    d, out = Path(a.data), Path(a.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model, revision=a.revision, max_crops=a.max_crops)
    model = AutoModelForImageTextToText.from_pretrained(a.model, revision=a.revision, dtype=getattr(torch, a.dtype),
                                                        device_map="auto").eval()
    refs = pd.read_parquet(d / "refs.parquet")
    qs = pd.read_parquet(d / "queries.parquet")
    if a.limit:
        qs = qs.head(a.limit)
    modes = a.modes.split(",")
    load = lambda p: Image.open(p).convert("RGB")  # noqa: E731
    mask = lambda p: np.asarray(Image.open(p)) > 127  # noqa: E731
    ref_cache = {}

    def references(cls, k):
        part = "hand" if cls == "hand" else "obj"
        r = refs[refs.cls == cls].sort_values("shot").head(k)
        o = []
        for key in r.key:
            if key + part not in ref_cache:
                ref_cache[key + part] = (load(d / "refs" / f"{key}.jpg"),
                                         interior_points(mask(d / "refs" / f"{key}_{part}.png"), a.n_points))
            o.append(ref_cache[key + part])
        return o

    def messages(img, cls, mode):
        kind, k = parse_mode(mode)
        nm = name_of(cls)
        if kind == "text":
            return [{"type": "image", "image": img}, {"type": "text", "text": f"Segment the {nm}."}]
        if kind == "held":
            return [{"type": "image", "image": img},
                    {"type": "text", "text": "Segment the object that the hand is holding."}]
        rs = references(cls, k)
        imgs = [{"type": "image", "image": ri} for ri, _ in rs] + [{"type": "image", "image": img}]
        pts = {"type": "points", "coordinates": [{"mm_ix": i, "x": x, "y": y}
                                                 for i, (_, p) in enumerate(rs) for x, y in p]}
        return imgs + [{"type": "text", "text": "Point to the corresponding points in the last image. "}, pts]

    def stage2(img, cls, mode, pts):
        what = "object" if parse_mode(mode)[0] == "img" else name_of(cls)
        return [{"type": "image", "image": img}, {"type": "text", "text": f"Segment the {what} at these points. "},
                {"type": "points", "coordinates": [{"mm_ix": 0, "x": x, "y": y} for x, y in pts]}]

    jobs = []
    for q in qs.itertuples():
        for cls, part in (("hand", "hand"), (q.grasp_obj, "obj")):
            for mode in modes:
                if mode == "held" and part == "hand":
                    continue
                if not (out / "masks" / f"{q.key}_{part}_{mode}.png").exists():
                    jobs.append((q.key, cls, part, mode))
    rows_f = out / "rows.parquet"
    rows = pd.read_parquet(rows_f).to_dict("records") if rows_f.exists() else []
    print(f"{len(qs)} queries, modes {modes}, {len(jobs)} prompts to run; {a.model} on "
          f"{torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}", flush=True)
    t0, img_cache = time.time(), {}

    def generate(contents):
        """One batched generate; per chat: answer text and the grounding elements (pixels of each image)."""
        chats = [[{"role": "user", "content": c}] for c in contents]
        sizes = [[(p["image"].height, p["image"].width) for p in c if p["type"] == "image"] for c in contents]
        inputs = proc.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt", processor_kwargs={"padding": True})
        inputs = inputs.to(model.device)
        gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, return_dict_in_generate=True)
        ids = gen.sequences[:, inputs["input_ids"].shape[1]:]
        els = proc.post_process_grounding(ids, gen.grounding, inputs, target_sizes=sizes)
        return [(proc.decode(ids[i], skip_special_tokens=True), els[i], len(sizes[i]) - 1) for i in range(len(contents))]

    def on_last(els, qi, typ):
        """Masks (typ 'segmentation') or points ('points') the answer puts on image qi."""
        o = []
        for e in els:
            if typ == "points" and e["type"] in ("points", "points_3d", "points_normal"):
                o += [tuple(p) for p, ii in zip(e["points"].tolist(), e["image_index"].tolist()) if ii == qi]
            elif typ == "segmentation" and e["type"] == "segmentation":
                o += [m.cpu().numpy().astype(bool) for m, ii in zip(e["masks"], e["image_index"].tolist()) if ii == qi]
        return o

    def run(batch):
        imgs = []
        for key, *_ in batch:
            if key not in img_cache:
                if len(img_cache) > 64:
                    img_cache.clear()
                img_cache[key] = load(d / "queries" / f"{key}.jpg")
            imgs.append(img_cache[key])
        ts = time.time()
        res = generate([messages(im, cls, mode) for im, (_, cls, _, mode) in zip(imgs, batch)])
        info = [{"text": t} for t, _, _ in res]
        two = [i for i, (_, _, _, mode) in enumerate(batch) if parse_mode(mode)[0] in ("img", "imgtext")]
        for i in two:  # stage 1 gave correspondence points on the query; stage 2 segments there
            pts = on_last(res[i][1], res[i][2], "points")
            info[i] = {"corr_text": res[i][0], "corr_pts": json.dumps([[round(x, 1), round(y, 1)] for x, y in pts])}
            res[i] = ("", [], 0)
            if pts:
                info[i]["stage2"] = pts
        s2 = [i for i in two if "stage2" in info[i]]
        if s2:
            for i, r in zip(s2, generate([stage2(imgs[i], batch[i][1], batch[i][3], info[i].pop("stage2")) for i in s2])):
                res[i] = r
                info[i]["text"] = r[0]
        dt = (time.time() - ts) / len(batch)
        for i, (key, cls, part, mode) in enumerate(batch):
            h, w = imgs[i].height, imgs[i].width
            ms = on_last(res[i][1], res[i][2], "segmentation")
            pm = np.zeros((h, w), bool)
            for m in ms:
                pm |= m
            Image.fromarray(pm.astype(np.uint8) * 255).save(out / "masks" / f"{key}_{part}_{mode}.png")
            rows.append({"key": key, "cls": cls, "part": part, "mode": mode, "n_masks": len(ms),
                         "pred_px": int(pm.sum()), "seconds": dt, **info[i]})

    # group by mode so a batch's prompts have similar lengths
    jobs.sort(key=lambda j: (j[3], j[0]))
    for s in range(0, len(jobs), a.batch):
        b = jobs[s:s + a.batch]
        try:
            run(b)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            for j in b:
                run([j])
        if (s // a.batch) % 20 == 0 or s + a.batch >= len(jobs):
            pd.DataFrame(rows).to_parquet(rows_f)
            done = s + len(b)
            print(f"{done}/{len(jobs)} prompts, {time.time() - t0:.0f}s, {(time.time() - t0) / done:.2f} s/prompt; "
                  f"last: {json.dumps(rows[-1].get('corr_text', ''))[:80]} {json.dumps(rows[-1].get('text', ''))[:80]}",
                  flush=True)
    pd.DataFrame(rows).to_parquet(rows_f)


if __name__ == "__main__":
    main()
