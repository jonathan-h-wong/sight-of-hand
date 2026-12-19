"""Molmo3 as the depth source for the crops (test-time depth resolution): does it recover each part's crop depth r
(scripts/joint/boxcrop.part_distance: the distance of the part's camera-frame AABB centre) and the ratio
rho = r_obj / r_hand on the M3 held-out frames?

  prep (CPU, needs S3):  python molmo_depth.py prep --out DIR
      For the eval keys of scripts/m3/jobs/eval_m3val.sh: <DIR>/queries.parquet (key, dataset, side, object name,
      K, W, H, GT r_hand / r_obj from the exported bench GT, eval boxes box_hand / box_obj) and <DIR>/img/<key>.jpg,
      <DIR>/lab/<key>.png (label map: 1 hand, 2 object). Images are the raw frames (left hands not mirrored).
  run (GPU):  python molmo_depth.py run --data DIR --model Molmo3-8B --out OUT
      Per frame, three prompts (the model card's wording), the camera's FoV from K in the box prompts:
        box_hand  "Find the 3D boxes for the <side> hand, vfov=<v> and hfov=<h>."
        box_obj   "Find the 3D boxes for the <object name>, vfov=<v> and hfov=<h>."
        pts       "How far are these points from the camera? " + 8 points inside each part's label region
      Rows (<OUT>/rows.parquet): every returned 3D box (projected centre pixel, centre depth, sizes, centre if given)
      and every point depth, plus the answer text. Scoring: score subcommand.
  score (CPU):  python molmo_depth.py score --data DIR --rows OUT/rows.parquet [--union EVAL_ROWS ...]
      r from a box = |centre| (or the projected centre pixel's ray at the centre depth); the box picked for a part is
      the one whose projected centre is inside (else nearest) that part's eval box. Point estimate: median point
      distance per part (front surface). Prints errors of r_hand, r_obj, rho against GT, beside rho = 1 and, with
      --union, the stock union-crop estimate from eval_pair --obj-depth union rows.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "m3"))

SETS = ("ho3d", "hoi4d", "arctic")
E = "s3://xray-hands/work/m3/eval_m3val_v1"
GT = "s3://xray-hands/eval/m3_heldout_v1"


def part_distance(V):
    V = np.asarray(V, np.float64)
    return float(np.linalg.norm((V.min(0) + V.max(0)) / 2))


def prep(a):
    import subprocess
    import boto3
    from molmo_check import obj_name
    sys.path.insert(0, str(ROOT / "scripts" / "b0"))
    from eval_b0 import BUCKET, load_sample_raw
    s3 = boto3.client("s3")
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "lab").mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    rows = []
    for ds in SETS:
        for src, dst in ((f"{E}/keys_{ds}.txt", tmp / f"keys_{ds}.txt"), (f"{GT}/{ds}/gt.npz", tmp / f"gt_{ds}.npz"),
                         (f"s3://xray-hands/work/m3/boxes_{ds}_v1/meta_val.parquet", tmp / f"meta_{ds}.parquet")):
            subprocess.run(["aws", "s3", "cp", "--quiet", src, str(dst)], check=True)
        z = np.load(tmp / f"gt_{ds}.npz", allow_pickle=True)
        meta = pd.read_parquet(tmp / f"meta_{ds}.parquet").set_index("key")
        prefix = str(z["prefix"])
        idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{prefix}/index.parquet")["Body"].read()))
        idx = idx.set_index("key")
        keys = [str(k) for k in z["keys"]]
        pos = {k: i for i, k in enumerate(keys)}
        for sh, ks in idx.loc[keys].reset_index().groupby("shard")["key"].apply(list).to_dict().items():
            raw = load_sample_raw(s3, prefix, sh, set(ks))
            for k in ks:
                if k not in raw:
                    continue
                i = pos[k]
                (out / "img" / f"{k}.jpg").write_bytes(raw[k]["jpg"])
                (out / "lab" / f"{k}.png").write_bytes(raw[k]["png"])
                ov = z[f"ycb_{int(z['ycb'][i])}_v"]
                P = z["obj_pose"][i]
                ov = ov @ P[:, :3].T + P[:, 3]
                m = meta.loc[k] if k in meta.index else None
                rows.append({"key": k, "dataset": ds, "side": str(z["side"][i]), "name": obj_name(f"{ds}:{idx.loc[k].grasp_obj}" if ":" not in str(idx.loc[k].grasp_obj) else idx.loc[k].grasp_obj).split("/")[0],
                             "K": z["K"][i].astype(np.float64).ravel().tolist(), "mirror": int(z["mirror"][i]),
                             "W": int(z["W"][i]), "H": int(z["H"][i]),
                             "r_hand": part_distance(z["hand_v"][i]), "r_obj": part_distance(ov),
                             "box_hand": None if m is None else list(map(float, m["box_hand"])),
                             "box_obj": None if m is None else list(map(float, m["box_obj"]))})
    q = pd.DataFrame(rows)
    # the GT export mirrors left frames (x -> -x, cx -> W-1-cx); the photos here are raw: un-mirror K and the boxes
    for j, r in q.iterrows():
        if r.mirror:
            K = np.array(r.K).reshape(3, 3)
            K[0, 2] = r.W - 1 - K[0, 2]
            q.at[j, "K"] = K.ravel().tolist()
    q["rho"] = q.r_obj / q.r_hand
    q.to_parquet(out / "queries.parquet")
    print(q.groupby("dataset")[["r_hand", "r_obj", "rho"]].describe().round(3).T.to_string())


def fov(K, W, H):
    K = np.asarray(K).reshape(3, 3)
    return float(np.degrees(2 * np.arctan(H / 2 / K[1, 1]))), float(np.degrees(2 * np.arctan(W / 2 / K[0, 0])))


def sample_points(lab, val, n, rng):
    from scipy.ndimage import binary_erosion
    m = lab == val
    e = binary_erosion(m, iterations=3)
    if e.sum() >= n:
        m = e
    ys, xs = np.nonzero(m)
    if not len(xs):
        return []
    j = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
    return [(float(xs[i]), float(ys[i])) for i in j]


def run(a):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.set_grad_enabled(False)
    d, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model, max_crops=a.max_crops)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto").eval()
    q = pd.read_parquet(d / "queries.parquet")
    if a.limit:
        q = q.head(a.limit)
    rng = np.random.default_rng(0)
    rows = []

    def ask(im, text, points=None):
        content = [{"type": "image", "image": im}, {"type": "text", "text": text}]
        if points:
            content.append({"type": "points", "coordinates": [{"mm_ix": 0, "x": x, "y": y} for x, y in points]})
        inputs = proc.apply_chat_template([[{"role": "user", "content": content}]], add_generation_prompt=True,
                                          tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, return_dict_in_generate=True)
        ids = gen.sequences[:, inputs["input_ids"].shape[1]:]
        els = proc.post_process_grounding(ids, gen.grounding, inputs, target_sizes=[[(im.height, im.width)]])[0]
        return proc.decode(ids[0], skip_special_tokens=True), els

    def tolist(v):
        return np.asarray(v.float().cpu() if hasattr(v, "cpu") else v, np.float64).tolist()

    for n, r in enumerate(q.itertuples()):
        im = Image.open(d / "img" / f"{r.key}.jpg").convert("RGB")
        lab = np.asarray(Image.open(d / "lab" / f"{r.key}.png"))
        vf, hf = fov(r.K, r.W, r.H)
        prompts = {"box_hand": f"Find the 3D boxes for the {r.side} hand, vfov={vf:.2f} and hfov={hf:.2f}.",
                   "box_obj": f"Find the 3D boxes for the {r.name}, vfov={vf:.2f} and hfov={hf:.2f}."}
        for mode, text in prompts.items():
            base = {"key": r.key, "mode": mode, "prompt": text}
            try:
                txt, els = ask(im, text)
                base["answer"] = txt[:500]
                nb = 0
                for e in els:
                    if e["type"] != "boxes_3d":
                        continue
                    pts, dep = tolist(e["points"]), tolist(e["depth"])
                    cen = tolist(e["centers"]) if "centers" in e and e["centers"] is not None else None
                    siz = tolist(e["sizes"]) if "sizes" in e else None
                    for b in range(len(dep)):
                        rows.append({**base, "b": b, "u": pts[b][0], "v": pts[b][1], "depth": dep[b],
                                     "center": json.dumps(cen[b]) if cen else None,
                                     "size": json.dumps(siz[b]) if siz else None})
                        nb += 1
                if not nb:
                    rows.append({**base, "b": -1})
            except Exception as ex:  # keep going: one bad answer is a missing estimate, not a failed run
                rows.append({**base, "b": -1, "error": repr(ex)[:300]})
        pts = {1: sample_points(lab, 1, a.n_points, rng), 2: sample_points(lab, 2, a.n_points, rng)}
        allp = pts[1] + pts[2]
        part = [1] * len(pts[1]) + [2] * len(pts[2])
        base = {"key": r.key, "mode": "pts", "prompt": "How far are these points from the camera? "}
        try:
            txt, els = ask(im, base["prompt"], allp)
            base["answer"] = txt[:500]
            got = 0
            for e in els:
                if e["type"] != "points_3d":
                    continue
                pp, dep = tolist(e["points"]), tolist(e["depth"])
                for j in range(len(dep)):
                    # match the answer point to the nearest asked point for its part label
                    dd = [np.hypot(pp[j][0] - x, pp[j][1] - y) for x, y in allp]
                    i = int(np.argmin(dd)) if dd else -1
                    rows.append({**base, "b": j, "u": pp[j][0], "v": pp[j][1], "depth": dep[j],
                                 "part": part[i] if i >= 0 else 0, "match_px": dd[i] if i >= 0 else np.nan})
                    got += 1
            if not got:
                rows.append({**base, "b": -1})
        except Exception as ex:
            rows.append({**base, "b": -1, "error": repr(ex)[:300]})
        if n < 3 or (n + 1) % 20 == 0:
            print(f"{n + 1}/{len(q)} {r.key}: " + " | ".join(str(x.get("answer", x.get("error", "")))[:160]
                                                         for x in rows[-3:]), flush=True)
            pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    pd.DataFrame(rows).to_parquet(out / "rows.parquet")


def box_r(row, K):
    if isinstance(row.get("center"), str):
        c = np.array(json.loads(row["center"]))
        return float(np.linalg.norm(c))
    ray = np.linalg.inv(K) @ np.array([row["u"], row["v"], 1.0])
    return float(row["depth"] * np.linalg.norm(ray))  # depth along z


def score(a):
    q = pd.read_parquet(Path(a.data) / "queries.parquet").set_index("key")
    R = pd.read_parquet(a.rows)
    est = []
    for k, g in R.groupby("key"):
        if k not in q.index:
            continue
        r = q.loc[k]
        K = np.array(r.K).reshape(3, 3)
        e = {"key": k, "dataset": r.dataset, "r_hand": r.r_hand, "r_obj": r.r_obj, "rho": r.rho}
        for part, mode, bx in (("hand", "box_hand", r.box_hand), ("obj", "box_obj", r.box_obj)):
            b = g[(g["mode"] == mode) & (g["b"] >= 0)]
            e[f"n_box_{part}"] = len(b)
            if len(b) and bx is not None:
                x0, y0, x1, y1 = bx  # eval boxes: raw (unmirrored) frame, as the photos here
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                inside = (b.u >= x0) & (b.u <= x1) & (b.v >= y0) & (b.v <= y1)
                dist = np.hypot(b.u - cx, b.v - cy) + np.where(inside, 0, 1e6)
                e[f"rb_{part}"] = box_r(b.loc[dist.idxmin()].to_dict(), K)
            p = g[(g["mode"] == "pts") & (g["b"] >= 0) & (g.get("part", 0) == (1 if part == "hand" else 2))]
            p = p[np.isfinite(p.depth) & (p.depth > 0)]
            if len(p):
                rays = np.linalg.inv(K) @ np.c_[p.u, p.v, np.ones(len(p))].T
                e[f"rp_{part}"] = float(np.median(p.depth.values * np.linalg.norm(rays, axis=0)))
        est.append(e)
    E_ = pd.DataFrame(est)
    for s in ("rb", "rp"):
        if f"{s}_hand" in E_ and f"{s}_obj" in E_:
            E_[f"{s}_rho"] = E_[f"{s}_obj"] / E_[f"{s}_hand"]
    if a.union:
        U = pd.concat([pd.read_parquet(f) for f in a.union])
        U = U[U.part == "rho"].set_index("key")
        E_["union_rho"] = E_.key.map(U["rho_aabb"])
        E_["union_front_rho"] = E_.key.map(U["rho_front"])
    E_["naive_rho"] = 1.0

    def rel(x, y):
        return (x / y - 1) * 100

    out = []
    for name, ds in [("all", E_)] + list(E_.groupby("dataset")):
        o = {"set": name, "n": len(ds)}
        for col, gt in (("rb_hand", "r_hand"), ("rb_obj", "r_obj"), ("rp_hand", "r_hand"), ("rp_obj", "r_obj")):
            if col in ds:
                v = rel(ds[col], ds[gt]).dropna()
                o[f"{col} bias%"], o[f"{col} |err|% med"], o[f"{col} n"] = v.median(), v.abs().median(), len(v)
        for col in ("rb_rho", "rp_rho", "union_rho", "union_front_rho", "naive_rho"):
            if col in ds:
                v = rel(ds[col], ds["rho"]).dropna()
                o[f"{col} |err|% med"], o[f"{col} |err|% p90"], o[f"{col} n"] = v.abs().median(), v.abs().quantile(.9), len(v)
        out.append(o)
    T = pd.DataFrame(out).set_index("set").T
    print(T.round(2).to_string())
    if a.out:
        E_.to_parquet(a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-crops", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--n-points", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("score")
    p.add_argument("--data", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--union", nargs="*")
    p.add_argument("--out")
    a = ap.parse_args()
    {"prep": prep, "run": run, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
