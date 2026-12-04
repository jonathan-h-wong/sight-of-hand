"""Deep supervision targets for the paired stage 1: per token, signed distance (mm, + outside, clipped +-30) from the
token's cell centre to the partner part's GT surface. CPU work, but needs the GT meshes (hoiaudit / data stack: the b0
GPU bootstrap).

For every key with both crop records (the hand encoding's crop_geo, the prep's object records): GT hand and object
meshes from the sample shards -> <out>/<key>.npz with hand (hand tokens to the object), obj (object tokens to the
hand): (4096,) float16, token order as the DiT (x slowest; sight_of_hand.pair.exchange.cell_centres).

    python prep_sdf.py --hand-geo 'crop_geo_train*.parquet' --obj-geo obj_geo_train.parquet --out /workspace/sdf/train
"""
import argparse
import glob
import io
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.pair.sdf import token_partner_sdf  # noqa: E402

_W = {}


def init(geo, out, data, prefix):
    import boto3
    from encode_b0 import Meshes
    _W.update(geo=geo, out=Path(out), prefix=prefix, s3=boto3.client("s3"), meshes=Meshes(data))
    from sight_of_hand.pair.exchange import cell_centres
    _W["cc"] = cell_centres(16).numpy().astype(np.float64)


def work(job):
    from eval_b0 import load_sample_raw
    shard, keys = job
    try:
        raw = load_sample_raw(_W["s3"], _W["prefix"], shard, set(keys))
    except Exception as e:
        return 0, f"{shard}: {e!r}"
    n, err = 0, None
    for key in keys:
        if key not in raw or (_W["out"] / f"{key}.npz").exists():
            continue
        try:
            z = np.load(io.BytesIO(raw[key]["npz"]))
            _, _, _, (hv, hf), (ov, of_) = _W["meshes"].soup(z)
            geos = {p: _W["geo"][p][key] for p in ("hand", "obj")}
            d = token_partner_sdf(geos, {"hand": (hv, hf), "obj": (ov, of_)}, _W["cc"])
            np.savez_compressed(_W["out"] / f"{key}.npz", **{p: v.astype(np.float16) for p, v in d.items()})
            n += 1
        except Exception as e:
            err = f"{key}: {e!r}"
    return n, err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-geo", nargs="+", required=True)
    ap.add_argument("--obj-geo", nargs="+", required=True)
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--bucket-index", default=None, help="index.parquet (default: from S3)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    from eval_b0 import BUCKET
    geo = {}
    for p, pats in (("hand", a.hand_geo), ("obj", a.obj_geo)):
        df = pd.concat([pd.read_parquet(f) for pat in pats for f in sorted(glob.glob(pat))]).drop_duplicates("key")
        geo[p] = {r["key"]: C.from_record(r) for r in df.to_dict("records")}
    keys = sorted(set(geo["hand"]) & set(geo["obj"]))
    if a.bucket_index:
        idx = pd.read_parquet(a.bucket_index)
    else:
        s3 = boto3.client("s3")
        idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx.set_index("key")
    keys = [k for k in keys if k in idx.index]
    if a.limit:
        keys = keys[:a.limit]
    geo = {p: {k: geo[p][k] for k in keys} for p in geo}
    jobs = list(idx.loc[keys].reset_index().groupby("shard")["key"].apply(list).to_dict().items())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    print(f"{len(keys)} keys in {len(jobs)} shards", flush=True)
    t0, done, errs = time.time(), 0, []
    with Pool(a.workers, initializer=init, initargs=(geo, a.out, a.data, a.prefix)) as pool:
        for i, (n, e) in enumerate(pool.imap_unordered(work, jobs)):
            done += n
            if e:
                errs.append(e)
            if i % 20 == 0:
                print(f"{i + 1}/{len(jobs)} shards, {done} keys, {time.time() - t0:.0f}s", flush=True)
    vals = [np.load(f)["hand"] for f in sorted(Path(a.out).glob("*.npz"))[:200]]
    near = float(np.mean([np.mean(np.abs(v) < 10) for v in vals])) if vals else np.nan
    s = {"keys": len(keys), "written": done, "errors": errs[:20], "n_errors": len(errs),
         "hand_tokens_within_10mm_of_object": near, "seconds": time.time() - t0}
    json.dump(s, open(Path(a.out) / "summary.json", "w"), indent=1)
    print(json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
