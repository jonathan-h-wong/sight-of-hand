"""Training / held-out frames for the M2 prompted amodal head (CPU), from the M2 ForeHOI set
(scripts/m2/forehoi_build.py). The M1 head trained on DexYCB frames with INSID3 prompts from DexYCB references; M2's
sees only renders.

Per frame (prep_prompted_train.py's layout, so train_prompted.py and insid3_train_masks.py read it unchanged):
  <key>.jpg   the render composited over a random Poly Haven HDRI crop (tone-mapped; the renders have a black
              background, which would make segmentation trivial), alpha = ForeHOI's hand + object masks, 1 px
              feathered; then a 512 x 384 (4:3, DexYCB's aspect) window containing hand and object
  <key>.png   RGBA 0/255: amodal hand, amodal object, visible hand, visible object (ray cast), same window
  index.parquet  key, grasp_obj (= object uid: INSID3's class), occlusion columns
References (--refs-out): INSID3 shots, each object's own clip at frame 0 (hand still far: the object "rendered by
itself"), composited the same way: refs/<key>.jpg, _hand.png, _obj.png, refs.parquet (key, cls, shot). Class
"hand" = the hand of --hand-shots refs of other objects, fixed for all frames (as M1's 5 hand references).

    python prep_prompted_m2.py --src s3://xray-hands/train/m2_forehoi_v1 --split train --max-frames 30000 \\
        --hdri /workspace/hdri --out /workspace/pa/train --refs-out /workspace/refs --part 0/4
"""
import argparse
import io
import os
import sys
import tarfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WO, HO = 512, 384
_BG = {}


def s3():
    import boto3
    return boto3.client("s3")


def split_s3(u):
    b, p = u[5:].split("/", 1)
    return b, p.rstrip("/")


def read_table(src, name):
    if src.startswith("s3://"):
        b, p = split_s3(src)
        return pd.read_parquet(io.BytesIO(s3().get_object(Bucket=b, Key=f"{p}/{name}")["Body"].read()))
    return pd.read_parquet(Path(src) / name)


def read_tar(src, rel):
    if src.startswith("s3://"):
        b, p = split_s3(src)
        return io.BytesIO(s3().get_object(Bucket=b, Key=f"{p}/{rel}")["Body"].read())
    return open(Path(src) / rel, "rb")


def hdri_list(d):
    if not d:  # --as-is
        return []
    return sorted(str(p) for p in Path(d).glob("*.hdr"))


def background(rng, hdris, size=512):
    """A tone-mapped crop of a random equirectangular HDRI, size x size."""
    import cv2
    p = hdris[int(rng.integers(len(hdris)))]
    if p not in _BG:
        if len(_BG) > 24:
            _BG.pop(next(iter(_BG)))
        im = cv2.imread(p, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
        _BG[p] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
    im = _BG[p]
    H, W = im.shape[:2]
    s = int(H * rng.uniform(0.12, 0.35))
    y = int(rng.uniform(0.3, 0.7) * H - s / 2)
    x = int(rng.integers(0, W - s))
    c = im[max(0, y):y + s, x:x + s]
    c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
    c = c / max(float(np.percentile(c, 50)), 1e-4) * rng.uniform(0.12, 0.35)  # exposure: median to mid-grey-ish
    c = c / (1 + c)  # Reinhard
    c = np.clip(c, 0, 1) ** (1 / 2.2)
    if rng.random() < 0.3:
        c = cv2.GaussianBlur(c, (0, 0), rng.uniform(1, 4))  # defocused background
    return (c * 255).astype(np.float32)


def composite(rgb, fg, rng, hdris):
    import cv2
    a = cv2.GaussianBlur(fg.astype(np.float32), (3, 3), 0.7)[..., None]
    bg = background(rng, hdris, rgb.shape[0])
    return np.clip(rgb.astype(np.float32) * a + bg * (1 - a), 0, 255).astype(np.uint8)


def window(m_union, rng, H=512):
    """Top row of a 384-row window holding the union's rows (random where it fits)."""
    ys = np.nonzero(m_union.any(1))[0]
    lo, hi = (ys.min(), ys.max()) if len(ys) else (0, H - 1)
    a, b = max(0, hi - HO + 1), min(lo, H - HO)
    return int(rng.integers(a, b + 1)) if a <= b else int(np.clip((lo + hi) // 2 - HO // 2, 0, H - HO))


def do_shard(job):
    """Frames of one shard tar: composited 4:3 crops."""
    import cv2
    from PIL import Image
    src, shard, keys, out, hdri_dir, seed = job
    hdris = hdri_list(hdri_dir)
    out = Path(out)
    want, got = set(keys), {}
    with tarfile.open(fileobj=read_tar(src, f"shards/{shard}")) as tf:
        for m in tf:
            k, ext = m.name.split(".", 1)
            if k in want and ext in ("jpg", "png", "am.png"):
                got.setdefault(k, {})[ext] = tf.extractfile(m).read()
    n = 0
    for k, f in got.items():
        rng = np.random.default_rng([seed, zlib.crc32(k.encode())])
        rgb = np.asarray(Image.open(io.BytesIO(f["jpg"])).convert("RGB"))
        lab = np.asarray(Image.open(io.BytesIO(f["png"])))
        am = np.asarray(Image.open(io.BytesIO(f["am.png"])))
        if hdris:  # v1 (ForeHOI renders): composite over an HDRI, 4:3 window
            im = composite(rgb, lab > 0, rng, hdris)
            y0, h = window((am[..., 0] > 127) | (am[..., 1] > 127), rng), HO
        else:  # --as-is (scene renders, already full frames with a background)
            im, y0, h = rgb, 0, rgb.shape[0]
        cv2.imwrite(str(out / f"{k}.jpg"), cv2.cvtColor(im[y0:y0 + h], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        Image.fromarray(am[y0:y0 + h], "RGBA").save(out / f"{k}.png")
        n += 1
    return shard, n


def do_refs(job):
    import cv2
    from PIL import Image
    src, tarname, keys, out, hdri_dir, seed = job
    hdris = hdri_list(hdri_dir)
    out = Path(out) / "refs"
    out.mkdir(parents=True, exist_ok=True)
    want, got = set(keys), {}
    with tarfile.open(fileobj=read_tar(src, f"refs/{tarname}")) as tf:
        for m in tf:
            name = m.name.split("/", 1)[1]
            k = name.rsplit(".", 1)[0]
            for sfx in ("_hand", "_obj"):
                if k.endswith(sfx):
                    k = k[:-len(sfx)]
            if k in want:
                got.setdefault(k, {})[name[len(k):]] = tf.extractfile(m).read()
    for k, f in got.items():
        rng = np.random.default_rng([seed + 1, zlib.crc32(k.encode())])
        rgb = np.asarray(Image.open(io.BytesIO(f[".jpg"])).convert("RGB"))
        mh = np.asarray(Image.open(io.BytesIO(f["_hand.png"]))) > 127
        mo = np.asarray(Image.open(io.BytesIO(f["_obj.png"]))) > 127
        if hdris:
            im = composite(rgb, mh | mo, rng, hdris)
            y0, h = window(mo, rng), HO
        else:
            im, y0, h = rgb, 0, rgb.shape[0]
        cv2.imwrite(str(out / f"{k}.jpg"), cv2.cvtColor(im[y0:y0 + h], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        Image.fromarray((mh[y0:y0 + h] * 255).astype(np.uint8)).save(out / f"{k}_hand.png")
        Image.fromarray((mo[y0:y0 + h] * 255).astype(np.uint8)).save(out / f"{k}_obj.png")
    return tarname, len(got)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-frames", type=int, default=30000)
    ap.add_argument("--hdri", default="", help="dir of Poly Haven .hdr files (v1 composites); empty = --as-is")
    ap.add_argument("--as-is", action="store_true", help="frames already have backgrounds and full framing "
                    "(scene renders, synth_scene_build.py): no composite, no window")
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs-out", required=True)
    ap.add_argument("--hand-shots", type=int, default=5)
    ap.add_argument("--part", default="0/1", help="i/n: this pod's shard tars (round-robin)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-occluder", action="store_true", help="leave out frames with the occluder augmentation")
    a = ap.parse_args()
    if a.as_is:
        a.hdri = ""
    idx = read_table(a.src, "index.parquet")
    refs = read_table(a.src, "refs.parquet")
    x = idx[(idx.split == a.split) & (idx.hand_modal_px > 0) & (idx.obj_modal_px > 0) & idx.uid.isin(set(refs.cls))]
    if a.drop_occluder and "aug_occluder" in x:  # a foreign object between camera and hand: rare in egocentric
        x = x[~x.aug_occluder.astype(bool)]           # video, and it teaches nothing about hand-object occlusion
    if len(x) > a.max_frames:  # whole objects first: every object, fewer frames each
        x = x.sample(frac=1, random_state=a.seed).groupby("uid").head(
            max(1, a.max_frames // x.uid.nunique())).head(a.max_frames)
    shards = sorted(x["shard"].unique())
    pi, pn = map(int, a.part.split("/"))
    x = x[x["shard"].isin(shards[pi::pn])]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{a.split} part {a.part}: {len(x)} frames, {x.uid.nunique()} objects, {x['shard'].nunique()} shards", flush=True)
    jobs = [(a.src, sh, list(g.key), str(out), a.hdri, a.seed) for sh, g in x.groupby("shard")]
    with ProcessPoolExecutor(a.workers) as ex:
        for sh, n in ex.map(do_shard, jobs):
            print(f"{sh}: {n}", flush=True)
    ok = [k for k in x.key if (out / f"{k}.jpg").exists()]
    cols = ["key", "uid", "grasp_obj", "clip", "view", "frame", "kind", "hand_visible_frac", "obj_occluded_by_hand_frac"]
    x[x.key.isin(ok)][[c for c in cols if c in x]].to_parquet(out / f"index_part{pi}.parquet")
    # references: every object in this part's frames, plus the fixed hand shots
    r = refs[refs.cls.isin(set(x.uid))].copy()
    hand_src = refs[refs.split == a.split].drop_duplicates("cls").sort_values("key").iloc[::97].head(a.hand_shots)
    hr = hand_src.assign(cls="hand", shot=range(len(hand_src)))
    rr = pd.concat([r, hr]).drop_duplicates(["key", "cls"])
    jobs = [(a.src, t, list(g.key.unique()), a.refs_out, a.hdri, a.seed) for t, g in rr.groupby("tar")]
    with ProcessPoolExecutor(a.workers) as ex:
        for t, n in ex.map(do_refs, jobs):
            print(f"refs {t}: {n}", flush=True)
    rr[["key", "cls", "shot", "clip"]].to_parquet(Path(a.refs_out) / "refs.parquet")
    print(f"done: {len(ok)} frames, {rr.cls.nunique()} reference classes", flush=True)


if __name__ == "__main__":
    main()
