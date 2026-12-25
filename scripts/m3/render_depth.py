"""Rendered depth for a built M3 set: the GT hand + object meshes ray-cast through the sample's camera, z in mm as
uint16 PNG (0 = no hit), one <key>.png per sample, in the format eval_pair.py --sensor-dir reads. A stand-in for a
depth sensor on sets without one (OakInk): exact depth on the labelled parts, nothing elsewhere.

    python scripts/m3/render_depth.py --prefix train/m3_oakink_v1 --gt gt.npz --out DIR
"""
import argparse
import io
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.amodal import raycast as RC  # noqa: E402

BUCKET = "xray-hands"


def depth(meshes, K, H, W):
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    V = np.concatenate(Vs)
    x0, x1, y0, y1 = RC._bbox(V, K, H, W)
    o, d = RC._rays(K, x0, x1, y0, y1)
    loc, ri, _ = RayMeshIntersector(trimesh.Trimesh(V, np.concatenate(Fs), process=False)).intersects_location(
        o, d, multiple_hits=False)
    z = np.zeros((y1 - y0) * (x1 - x0))
    z[ri] = loc[:, 2]
    out = np.zeros((H, W), np.uint16)
    out[y0:y1, x0:x1] = np.clip(np.round(z * 1000), 0, 65535).reshape(y1 - y0, x1 - x0).astype(np.uint16)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", required=True, help="a gt.npz with mano_f (right-hand MANO faces; OakInk is right-handed)")
    a = ap.parse_args()
    hf = np.load(a.gt)["mano_f"].astype(np.int64)
    import boto3
    s3 = boto3.client("s3")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx[idx.split == a.split].set_index("key")
    n = 0
    for sh, g in idx.groupby("shard"):
        with tempfile.TemporaryFile() as t:
            s3.download_fileobj(BUCKET, f"{a.prefix}/shards/{sh}", t)
            t.seek(0)
            with tarfile.open(fileobj=t) as tf:
                for m in tf:
                    k = m.name[:-4]
                    if not m.name.endswith(".npz") or k not in g.index:
                        continue
                    z = np.load(io.BytesIO(tf.extractfile(m).read()))
                    P = z["obj_pose"].astype(np.float64)
                    ov = z["obj_v"].astype(np.float64) @ P[:, :3].T + P[:, 3]
                    r = g.loc[k]
                    D = depth([(z["hand_v"].astype(np.float64), hf), (ov, z["obj_f"].astype(np.int64))],
                              z["K"].astype(np.float64), int(r.H), int(r.W))
                    Image.fromarray(D).save(Path(a.out) / f"{k}.png")
                    n += 1
    print(n, "depth maps")


if __name__ == "__main__":
    main()
