"""Box tables for the M3 box-crop encodes and train_pair: an M3 builder index (gt_box_hand, gt_box_obj, W, H) ->
  boxes_<part>_<split>.parquet (key, box)   encode_b0.py --crop-boxes
  meta_<split>.parquet                      train_pair.py --meta (key, side, box_hand, box_obj, box_src_*, gt boxes)
Every split's boxes are GT boxes resampled with the empirical deployed-box error (s3://xray-hands/work/joint/jitter.json,
sight_of_hand.joint.boxcrop.jitter_box_empirical), centres clamped to the sample's own image size; seeded per key.
(The DexYCB val set uses the deployed v2 boxes instead; real M3 val frames have no deployed boxes yet.)

    python scripts/m3/make_boxes_m3.py --prefix train/m3_arctic_v1 --out s3://xray-hands/work/m3/boxes_arctic_v1
"""
import argparse
import io
import json
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.joint import boxcrop as BC  # noqa: E402

BUCKET = "xray-hands"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True, help="s3:// prefix or local dir")
    ap.add_argument("--jitter", default="work/joint/jitter.json")
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    err = json.loads(s3.get_object(Bucket=BUCKET, Key=a.jitter)["Body"].read())
    rows = []
    for r in idx.itertuples():
        rng = np.random.default_rng(zlib.crc32(r.key.encode()))
        bh = BC.jitter_box_empirical(r.gt_box_hand, rng, err["hand"], W=r.W, H=r.H)
        bo = BC.jitter_box_empirical(r.gt_box_obj, rng, err["obj"], W=r.W, H=r.H)
        rows.append({"key": r.key, "split": r.split, "side": r.side, "box_hand": list(map(float, bh)),
                     "box_obj": list(map(float, bo)), "box_src_hand": "jitter", "box_src_obj": "jitter",
                     "gt_box_hand": list(map(float, r.gt_box_hand)), "gt_box_obj": list(map(float, r.gt_box_obj))})
    m = pd.DataFrame(rows)
    out = Path(tempfile.mkdtemp())
    for sp, g in m.groupby("split"):
        g.drop(columns="split").to_parquet(out / f"meta_{sp}.parquet")
        for p in ("hand", "obj"):
            pd.DataFrame({"key": g.key, "box": g[f"box_{p}"], "box_src": g[f"box_src_{p}"]}) \
                .to_parquet(out / f"boxes_{p}_{sp}.parquet")
        print(sp, len(g))
    if a.out.startswith("s3://"):
        b, k = a.out[5:].split("/", 1)
        for f in out.iterdir():
            s3.upload_file(str(f), b, f"{k}/{f.name}")
    else:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for f in out.iterdir():
            f.rename(Path(a.out) / f.name)


if __name__ == "__main__":
    main()
