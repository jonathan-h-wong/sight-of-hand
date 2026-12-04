"""Ground truth for the DexYCB common benchmark split, in one file the scorer (sight-of-hand-eval scripts/bench/score.py)
reads without MANO or DexYCB on disk. CPU.

From the B0 test shards (the same records eval_pair.py scores against): per key, camera frame, metres
  hand_v (778,3), joints (21,3; MANO order, 16 regressed + 5 tips), obj_pose (3,4), ycb (YCB id 1..21), K (3,3)
plus the 20 YCB meshes (DexYCB models/*/textured_simple.obj, metres, model frame) and the right MANO J_regressor
(16,778) and fingertip vertex ids, so a method's MANO-topology hand gets the same 21 joints as the GT.

    python scripts/bench/export_gt.py --keys keys.txt --models dexycb/models --mano mano_v1_2/models --out gt_lcd_v1.npz
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
from sight_of_hand.b0.mano_fit import TIPS, Mano  # noqa: E402

BUCKET, PREFIX = "xray-hands", "train/b0_dexycb_s0_v1"
YCB = ["002_master_chef_can", "003_cracker_box", "004_sugar_box", "005_tomato_soup_can", "006_mustard_bottle",
       "007_tuna_fish_can", "008_pudding_box", "009_gelatin_box", "010_potted_meat_can", "011_banana", "019_pitcher_base",
       "021_bleach_cleanser", "024_bowl", "025_mug", "035_power_drill", "036_wood_block", "037_scissors",
       "040_large_marker", "051_large_clamp", "052_extra_large_clamp", "061_foam_brick"]  # DexYCB ids 1..21


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--mano", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    keys = Path(a.keys).read_text().split()
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/index.parquet")["Body"].read()))
    idx = idx.drop_duplicates("key").set_index("key").loc[keys]
    rec = {}
    for sh, ks in idx.reset_index().groupby("shard")["key"].apply(set).items():
        import tarfile
        body = io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/shards/{sh}")["Body"].read())
        with tarfile.open(fileobj=body) as tf:
            for m in tf:
                k, ext = m.name.rsplit(".", 1)
                if k in ks and ext == "npz":
                    rec[k] = dict(np.load(io.BytesIO(tf.extractfile(m).read())))
        print(sh, len(rec), flush=True)
    assert len(rec) == len(keys), (len(rec), len(keys))
    out = {"keys": np.array(keys)}
    for f in ("hand_v", "joints", "obj_pose", "K"):
        out[f] = np.stack([np.asarray(rec[k][f], np.float64) for k in keys])
    out["ycb"] = np.array([int(rec[k]["ycb"]) for k in keys])
    for i, name in enumerate(YCB, 1):
        p = Path(a.models) / name / "textured_simple.obj"
        if p.exists():
            m = trimesh.load(p, process=False, force="mesh")
            out[f"ycb_{i}_v"], out[f"ycb_{i}_f"] = np.asarray(m.vertices), np.asarray(m.faces)
    mano = Mano(a.mano, "right")
    out["J_regressor"] = mano.J_regressor.cpu().numpy()
    out["tips"] = np.array(TIPS)
    out["mano_f"] = np.asarray(mano.faces, np.int64)
    # joint conventions: stored `joints` are DexYCB's labels (manopth skeleton, DexYCB order: wrist, then thumb, index,
    # middle, ring, little, base to tip). The scorer uses one convention for every method: regressor on the mesh
    # vertices + tips, reordered to DexYCB order by `perm` (joints_reg = joints_of(V)[perm]); joints_reg is the GT.
    P = np.stack([mano.joints_of(v) for v in out["hand_v"]])
    D = np.linalg.norm(P[:, :, None] - out["joints"][:, None], axis=-1).mean(0)
    perm = D.argmin(0)
    assert sorted(perm.tolist()) == list(range(21)), perm
    out["perm"], out["joints_reg"] = perm, P[:, perm]
    print("regressor (reordered) vs label joints, mean mm per joint:", (D[perm, range(21)] * 1000).round(1).tolist(),
          flush=True)
    np.savez_compressed(a.out, **out)
    print("wrote", a.out, {k: v.shape for k, v in out.items() if not k.startswith("ycb_")}, flush=True)


if __name__ == "__main__":
    main()
