"""obj_geo_<split>.parquet without a GPU encode: the object crop records encode_b0.py --crop obj --crop-boxes writes
(boxcrop.box_crop(meta box_obj, K, part_distance(object vertices), pad, px) -> crop.to_record), from the sample shards.

    python scripts/m3/obj_geo_cpu.py --prefix train/m3_oakink_v1 --boxes s3://xray-hands/work/m3/boxes_oakink_v1 --split val
"""
import argparse
import io
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.joint import boxcrop as BC  # noqa: E402

BUCKET = "xray-hands"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--pad", type=float, default=1.5)
    ap.add_argument("--px", type=int, default=512)
    ap.add_argument("--keys", help="only these keys (check against an existing table)")
    ap.add_argument("--out", help="default: <boxes>/obj_geo_<split>.parquet")
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    bb, bp = a.boxes[5:].split("/", 1)
    box = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=bb, Key=f"{bp}/boxes_obj_{a.split}.parquet")["Body"].read()))
    box = dict(zip(box.key, box.box))
    want = set(Path(a.keys).read_text().split()) if a.keys else None
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx[idx.split == a.split]
    if want:
        idx = idx[idx.key.isin(want)]
    recs = []
    for sh, g in idx.groupby("shard"):
        ks = set(g.key)
        with tempfile.TemporaryFile() as t:
            s3.download_fileobj(BUCKET, f"{a.prefix}/shards/{sh}", t)
            t.seek(0)
            with tarfile.open(fileobj=t) as tf:
                for m in tf:
                    k = m.name[:-4]
                    if not m.name.endswith(".npz") or k not in ks or k not in box:
                        continue
                    z = np.load(io.BytesIO(tf.extractfile(m).read()))
                    if "obj_v" not in z:
                        raise SystemExit("YCB-referenced samples: use the GPU encode's crop records")
                    V0 = z["obj_v"].astype(np.float64)
                    P = z["obj_pose"].astype(np.float64)
                    V = V0 @ P[:, :3].T + P[:, 3]
                    geo = BC.box_crop(box[k], z["K"].astype(np.float64), BC.part_distance(V), a.pad, a.px)
                    geo.setdefault("pad", a.pad)
                    recs.append({"key": k, **C.to_record(geo)})
    df = pd.DataFrame(recs)
    out = a.out or f"{a.boxes}/obj_geo_{a.split}.parquet"
    if out.startswith("s3://"):
        b = io.BytesIO()
        df.to_parquet(b)
        ob, op = out[5:].split("/", 1)
        s3.put_object(Bucket=ob, Key=op, Body=b.getvalue())
    else:
        df.to_parquet(out)
    print(len(df), "records ->", out)


if __name__ == "__main__":
    main()
