"""Ground truth for the M3 held-out frames (scripts/m3/jobs/eval_m3val.sh: 40 contact frames per set, HO3D / HOI4D /
ARCTIC val), in the format of the DexYCB common-split gt.npz (scripts/bench/export_gt.py), so sight-of-hand-eval's
scorer and competitor runners read it unchanged. CPU.

Differences from the DexYCB file, all forced by the data:
- Objects are not a fixed YCB set: each frame gets its own mesh, posed into the camera frame, as ycb_<i>_v / ycb_<i>_f
  with ycb = i and obj_pose = [I | 0]. HO3D's YCB meshes come from the lcd_v1 file.
- Left hands are mirrored into right hands, since the competitors (HORT, MCC-HO) and the scorer's regressor are
  right-hand only. x -> -x for the hand, the object (faces reversed so normals stay outward) and the camera
  (K: cx -> W - 1 - cx). Every method's input image for such a frame is mirrored the same way (mirror = 1), and our
  predictions are mirrored by the converter.
- joints = joints_reg (MANO regressor + tips on the GT vertices, DexYCB order via the lcd_v1 perm): the datasets'
  label joints use different skeletons, so the scorer's label-joint metric is not meaningful here.
Also stored: prefix (sample bucket prefix for the image), W, H, side (original).

    python scripts/bench/export_gt_m3.py --dataset hoi4d --keys keys_hoi4d.txt --lcd-gt gt_lcd_v1.npz --out gt.npz
"""
import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "xray-hands"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["ho3d", "hoi4d", "arctic", "oakink"])
    ap.add_argument("--keys", required=True)
    ap.add_argument("--lcd-gt", required=True, help="DexYCB lcd_v1 gt.npz (J_regressor, tips, perm, mano_f)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    prefix = f"train/m3_{a.dataset}_v1"
    keys = Path(a.keys).read_text().split()
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{prefix}/index.parquet")["Body"].read()))
    idx = idx.drop_duplicates("key").set_index("key").loc[keys]
    rec = {}
    for sh, ks in idx.reset_index().groupby("shard")["key"].apply(set).items():
        body = io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{prefix}/shards/{sh}")["Body"].read())
        with tarfile.open(fileobj=body) as tf:
            for m in tf:
                k, ext = m.name.rsplit(".", 1)
                if k in ks and ext == "npz":
                    rec[k] = dict(np.load(io.BytesIO(tf.extractfile(m).read())))
        print(sh, len(rec), flush=True)
    assert len(rec) == len(keys), (len(rec), len(keys))
    L = np.load(a.lcd_gt)
    R, tips, perm = L["J_regressor"], L["tips"], L["perm"]
    out = {"keys": np.array(keys), "J_regressor": R, "tips": tips, "perm": perm, "mano_f": L["mano_f"],
           "prefix": np.array(prefix), "dataset": np.array(a.dataset)}
    hv, K, mir, W, H, side = [], [], [], [], [], []
    for i, k in enumerate(keys):
        r, row = rec[k], idx.loc[k]
        m = str(r["side"]) == "left"
        v = np.asarray(r["hand_v"], np.float64)
        P = np.asarray(r["obj_pose"], np.float64)
        if "obj_v" in r:
            V0, F0 = r["obj_v"], r["obj_f"]
        else:  # HO3D: YCB objects by DexYCB id; the lcd_v1 file holds those meshes (model frame)
            V0, F0 = L[f"ycb_{int(r['ycb'])}_v"], L[f"ycb_{int(r['ycb'])}_f"]
        ov = np.asarray(V0, np.float64) @ P[:, :3].T + P[:, 3]
        of = np.asarray(F0, np.int64)
        Kk = np.asarray(r["K"], np.float64).copy()
        if m:
            v[:, 0] *= -1
            ov[:, 0] *= -1
            of = of[:, ::-1].copy()
            Kk[0, 2] = row.W - 1 - Kk[0, 2]
        hv.append(v)
        K.append(Kk)
        out[f"ycb_{i}_v"], out[f"ycb_{i}_f"] = ov, of
        mir.append(int(m))
        W.append(int(row.W))
        H.append(int(row.H))
        side.append(str(r["side"]))
    out["hand_v"], out["K"] = np.stack(hv), np.stack(K)
    out["ycb"] = np.arange(len(keys))
    out["obj_pose"] = np.tile(np.c_[np.eye(3), np.zeros(3)], (len(keys), 1, 1))
    out["mirror"], out["W"], out["H"], out["side"] = np.array(mir), np.array(W), np.array(H), np.array(side)
    J = np.stack([np.r_[R @ v, v[tips]][perm] for v in out["hand_v"]])
    out["joints_reg"] = out["joints"] = J
    np.savez_compressed(a.out, **out)
    print("wrote", a.out, len(keys), "frames,", int(np.sum(mir)), "mirrored", flush=True)


if __name__ == "__main__":
    main()
