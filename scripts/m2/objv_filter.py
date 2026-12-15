#!/usr/bin/env python3
"""Quality filter for the M2 Objaverse pool (clutter / distractors / held objects), from objv_thumbs.py's output:

    python objv_filter.py --thumbs DIR --meta-dir DIR --uids uids.parquet --out DIR [--thr 0.5]

Per uid, three kinds of evidence:
  clip   CLIP ViT-L/14 zero-shot on the two thumbnails (image embeddings averaged): softmax over everyday-object
         prompts (kept) vs. failure prompts (abstract shape, character, untextured grey model, broken scan, flat card,
         furniture, building, ...); p_good = the probability mass on the everyday-object prompts.
  mesh   objv_thumbs stats: import ok, an image texture or >= 2 materials or vertex colours (not one flat colour),
         not a sheet (thinnest extent >= 3 % of the longest), faces <= 500K.
  meta   Objaverse annotations (allenai/objaverse metadata): not age-restricted, not animated.
keep = clip p_good >= thr and the mesh / meta rules. Writes scores.parquet (uid, split, every score and flag, keep)
and contact sheets (sheet_keep_*.jpg, sheet_drop_*.jpg: random kept / dropped, the drops' reason in the caption).
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

R3D = "a 3D render of {}"  # every thumbnail is a render on a grey studio floor: both sides share the template
GOOD = [R3D.format(x) for x in (
    "an everyday household object", "a kitchen appliance", "a kitchen utensil", "a cup, mug or bowl",
    "a bottle or a can", "a box or a package", "a hand tool", "a toy", "a small electronic device", "fruit or food",
    "a book or stationery", "a small decorative object", "a shoe or a clothing item", "sports equipment",
    "a potted plant", "a wooden block", "a container or a jar")]
BAD = [R3D.format(x) for x in (
    "an abstract geometric shape", "a cartoon character", "a human figure or a statue of a person",
    "a featureless white blob", "a broken low-quality 3D scan with holes", "a flat sign, card or poster",
    "a large piece of furniture", "a building or a room", "a creature or a monster", "a weapon",
    "a text logo", "a vehicle", "a pile of random floating parts", "a diorama or a miniature scene")]


def _t(x):
    """transformers 5 returns an output object (projected embeddings in pooler_output), 4.x a tensor."""
    return x if hasattr(x, "norm") else x.pooler_output


def clip_scores(thumbs, uids, device):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-large-patch14"
    dt = torch.float16 if device.startswith("cuda") else torch.float32
    model = CLIPModel.from_pretrained(name, torch_dtype=dt).to(device).eval()
    proc = CLIPProcessor.from_pretrained(name)
    with torch.no_grad():
        t = proc(text=GOOD + BAD, return_tensors="pt", padding=True).to(device)
        te = _t(model.get_text_features(**t))
        te = te / te.norm(dim=-1, keepdim=True)
        out = {}
        for i in range(0, len(uids), 64):
            chunk = [u for u in uids[i:i + 64] if (Path(thumbs) / f"{u}_0.jpg").exists()]
            if not chunk:
                continue
            ims = [Image.open(Path(thumbs) / f"{u}_{v}.jpg").convert("RGB") for u in chunk for v in (0, 1)]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, dt)
            ie = _t(model.get_image_features(pixel_values=px))
            ie = ie / ie.norm(dim=-1, keepdim=True)
            ie = ie.view(len(chunk), 2, -1).mean(1)
            ie = ie / ie.norm(dim=-1, keepdim=True)
            p = (100 * ie @ te.T).float().softmax(-1).cpu().numpy()
            for u, pr in zip(chunk, p):
                k = int(pr.argmax())
                out[u] = {"p_good": float(pr[:len(GOOD)].sum()), "top": (GOOD + BAD)[k], "top_p": float(pr[k])}
            print(f"clip {i + len(chunk)}/{len(uids)}", flush=True)
    return out


def meta_rows(meta_dir, uids):
    want, out = set(uids), {}
    for f in sorted(Path(meta_dir).glob("*.json.gz")):
        d = json.loads(gzip.decompress(f.read_bytes()))
        for u in want & set(d):
            m = d[u]
            out[u] = {"name": m.get("name", ""), "age_restricted": bool(m.get("isAgeRestricted")),
                      "animated": int(m.get("animationCount") or 0) > 0,
                      "tags": ",".join(t.get("name", "") for t in m.get("tags", []))[:200]}
    return out


def sheet(df, thumbs, path, cap, n=48, seed=0):
    from PIL import Image, ImageDraw
    df = df.sample(min(n, len(df)), random_state=seed) if len(df) else df
    cols, tw = 8, 192
    im = Image.new("RGB", (cols * tw, ((len(df) + cols - 1) // cols) * (tw + 28) or 1), "white")
    dr = ImageDraw.Draw(im)
    for i, r in enumerate(df.itertuples()):
        x, y = (i % cols) * tw, (i // cols) * (tw + 28)
        p = Path(thumbs) / f"{r.uid}_0.jpg"
        if p.exists():
            im.paste(Image.open(p).convert("RGB").resize((tw, tw)), (x, y))
        dr.text((x + 2, y + tw + 1), cap(r)[:34], fill="black")
        dr.text((x + 2, y + tw + 13), f"{r.p_good:.2f} {r.top[:24]}", fill="black")
    im.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thumbs", required=True)
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--uids", required=True, help="parquet with uid, split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(a.uids)[["uid", "split"]].drop_duplicates("uid")
    st = {}
    for line in open(Path(a.thumbs) / "stats.jsonl"):
        r = json.loads(line)
        st[r["uid"]] = r
    uids = pool.uid.tolist()
    cs = clip_scores(a.thumbs, uids, a.device)
    mt = meta_rows(a.meta_dir, uids)
    rows = []
    for u, sp in zip(pool.uid, pool.split):
        s, c, m = st.get(u, {"ok": False, "error": "not rendered"}), cs.get(u), mt.get(u, {})
        r = {"uid": u, "split": sp, "render_ok": bool(s.get("ok")), "error": s.get("error", ""),
             "n_faces": s.get("n_faces", 0), "n_mat": s.get("n_mat", 0), "n_img": s.get("n_img", 0),
             "vcol": bool(s.get("vcol", False)), "thin": float(s["ext"][0]) if s.get("ext") else 0.0,
             "p_good": c["p_good"] if c else 0.0, "top": c["top"] if c else "", "name": m.get("name", ""),
             "age_restricted": m.get("age_restricted", False), "animated": m.get("animated", False)}
        why = []
        if not r["render_ok"]:
            why.append("import")
        if not (r["n_img"] > 0 or r["n_mat"] >= 2 or r["vcol"]):
            why.append("flat")
        if r["thin"] < 0.03:
            why.append("sheet")
        if r["n_faces"] > 500_000:
            why.append("heavy")
        if r["age_restricted"] or r["animated"]:
            why.append("meta")
        if r["p_good"] < a.thr:
            why.append("clip")
        r["why"], r["keep"] = ",".join(why), not why
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "scores.parquet")
    print(f"{df.keep.sum()} / {len(df)} kept (thr {a.thr}); by split:")
    print(df.groupby("split").keep.agg(["sum", "count"]).to_string())
    print("drop reasons:", df[~df.keep].why.str.split(",").explode().value_counts().to_dict())
    print("p_good quantiles:", df.p_good.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict())
    for i in range(2):
        sheet(df[df.keep], a.thumbs, out / f"sheet_keep_{i}.jpg", lambda r: r.name or r.uid[:8], seed=i)
        sheet(df[~df.keep & df.render_ok], a.thumbs, out / f"sheet_drop_{i}.jpg", lambda r: r.why, seed=i)
    sheet(df[(df.p_good - a.thr).abs() < 0.1], a.thumbs, out / "sheet_border.jpg",
          lambda r: ("keep " if r.keep else "drop ") + r.why)


if __name__ == "__main__":
    main()
