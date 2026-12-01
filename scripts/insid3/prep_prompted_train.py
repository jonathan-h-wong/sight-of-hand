"""Training frames for the prompted full-image amodal head (CPU; run on the pod, next to the S3 bucket).

Every DexYCB s0 TRAIN frame with both the hand and the grasped object visible: <out>/<key>.jpg (full 640x480 frame)
and <key>.png (RGBA uint8 0/255 = amodal hand, amodal object, visible hand, visible object, from the amodal mask
store), plus <out>/index.parquet.

    python prep_prompted_train.py --out /workspace/pa/train [--limit N]
"""
import argparse
import io
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.amodal import store  # noqa: E402
from sight_of_hand.amodal.raycast import unpack  # noqa: E402

BUCKET = "xray-hands"
PREFIX = "train/b0_dexycb_s0_v1"


def shard(sh, g, out):
    """One frame shard: its JPEGs from the tar, and the 4 masks of each of its frames (one npz per sequence/camera)."""
    import boto3
    s3 = boto3.client("s3")
    out = Path(out)
    want = set(g.key)
    body = io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/shards/{sh}")["Body"].read())
    with tarfile.open(fileobj=body) as tf:
        for m in tf:
            k, ext = m.name.rsplit(".", 1)
            if k in want and ext == "jpg":
                (out / f"{k}.jpg").write_bytes(tf.extractfile(m).read())
    for _, gg in g.groupby(["seq", "serial"]):
        r0 = gg.iloc[0]
        z = store.read_npz("dexycb", {"shard": r0["mshard"], "offset": r0["offset"], "size": r0["size"]}, s3)
        arr = {n: z[n] for n in store.NAMES}  # each NpzFile access decompresses: once per group
        for _, r in gg.iterrows():
            m = np.stack([unpack(arr[n][int(r["row"])], int(r["W"])) for n in store.NAMES], -1)  # H,W,4
            Image.fromarray((m * 255).astype(np.uint8), "RGBA").save(out / f"{r['key']}.png")
    return sh, len(g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--shard", default="0/1", help="i/n: this part's frame shards (round-robin over the sorted tar shards)")
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/index.parquet")["Body"].read()))
    sidx = store.read_index("dexycb").assign(serial=lambda d: d.cam.astype(str))
    cols = ["seq", "serial", "frame", "row", "shard", "offset", "size", "W", "hand_visible_frac",
            "obj_occluded_by_hand_frac"]
    v = idx.merge(sidx[cols].rename(columns={"shard": "mshard"}), on=["seq", "serial", "frame"], how="inner")
    v = v[(v.split == a.split) & (v.hand_modal_px > 0) & (v.obj_modal_px > 0)]
    if a.limit:
        v = v.iloc[np.random.default_rng(0).permutation(len(v))[:a.limit]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{a.split}: {len(v)} frames, {v['shard'].nunique()} shards", flush=True)

    si, sn = map(int, a.shard.split("/"))
    v = v[v["shard"].isin(sorted(v["shard"].unique())[si::sn])]
    print(f"part {a.shard}: {len(v)} frames", flush=True)
    jobs = [(sh, v[v["shard"] == sh], str(out)) for sh in sorted(v["shard"].unique())]
    with ProcessPoolExecutor(a.workers) as ex:  # processes: unpacking and PNG encoding are GIL-bound
        for sh, n in ex.map(shard, *zip(*jobs)):
            print(f"shard {sh}: {n}", flush=True)
    ok = [k for k in v.key if (out / f"{k}.jpg").exists() and (out / f"{k}.png").exists()]
    v[v.key.isin(ok)][["key", "seq", "serial", "frame", "grasp_obj", "side", "hand_visible_frac",
                       "obj_occluded_by_hand_frac"]].to_parquet(out / "index.parquet")
    print(f"done: {len(ok)}/{len(v)} frames", flush=True)


if __name__ == "__main__":
    main()
