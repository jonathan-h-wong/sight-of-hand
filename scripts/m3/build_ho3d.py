"""M3 builder: HO-3D v3 train split -> B0 sample contract (scripts/m3/m3_common.py).

Frames: grounded clean contact frames of s3://xray-hands/eval/ho3d/grounded_v1 (train split only; HO3D's evaluation
split stays out of training) every --stride-th, + approach frames (--approach-frac). Val: sequences whose crc32 % 12 == 0.
Labels (sight-of-hand-eval hoiaudit/sources/ho3d.py): MANO right, flat_hand_mean=True, handPose/handBeta/handTrans;
object = YCB textured_simple at objRot/objTrans; both in the OpenGL camera frame -> OpenCV by X * (1, -1, -1).
Images and metas are read from raw/ho3d_v3/HO3D_v3/HO3D_v3.zip by range requests (no full download).

    PYTHONPATH=.:$EVAL python scripts/m3/build_ho3d.py --data DATA --out-prefix train/m3_ho3d_v1 --workers 16
DATA holds mano/mano_v1_2/models and dexycb/models/<ycb>/textured_simple.obj.
"""
import argparse
import io
import os
import pickle
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import m3_common as M  # noqa: E402

ZIP = "raw/ho3d_v3/HO3D_v3/HO3D_v3.zip"
FLIP = np.array([1.0, -1.0, -1.0])
YCB_ID = {"002_master_chef_can": 1, "003_cracker_box": 2, "004_sugar_box": 3, "005_tomato_soup_can": 4,
          "006_mustard_bottle": 5, "007_tuna_fish_can": 6, "008_pudding_box": 7, "009_gelatin_box": 8,
          "010_potted_meat_can": 9, "011_banana": 10, "019_pitcher_base": 11, "021_bleach_cleanser": 12,
          "024_bowl": 13, "025_mug": 14, "035_power_drill": 15, "036_wood_block": 16, "037_scissors": 17,
          "040_large_marker": 18, "051_large_clamp": 19, "052_extra_large_clamp": 20, "061_foam_brick": 21}


def split_of(seq):
    sp, name = seq.split("/")
    if sp != "train":
        return None
    return "val" if zlib.crc32(name.encode()) % 12 == 0 else "train"


def central_dir(cache):
    from hoiaudit import s3zip
    if cache and Path(cache).exists():
        return pickle.load(open(cache, "rb"))
    cd = M.retry(s3zip.central_dir, M.BUCKET, ZIP)
    if cache:
        pickle.dump(cd, open(cache, "wb"))
    return cd


_MESH = {}


def ycb_mesh(data, name):
    if name not in _MESH:
        import trimesh
        m = trimesh.load(Path(data) / "dexycb" / "models" / name / "textured_simple.obj", process=False, force="mesh")
        _MESH[name] = (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64))
    return _MESH[name]


def process(args):
    tag, sel, a = args
    import boto3
    from PIL import Image
    from hoiaudit import s3zip
    from hoiaudit.sources import common
    common.MANO_DIR = Path(a.data) / "mano" / "mano_v1_2" / "models"
    mano = common.mano("right", True)
    s3 = boto3.client("s3")
    cd = central_dir(a.cd_cache)
    es = {e["name"]: e for e in cd["entries"]}
    wr = M.Writer(s3, a.out_prefix, tag, a.work, dry=a.dry)

    def fetch(r):
        base = f"{r.seq}/{{}}/{int(r.frame):04d}"
        try:
            jpg = M.retry(s3zip.read_entry, M.BUCKET, ZIP, es[base.format("rgb") + ".jpg"], cd["shift"])
            meta = M.retry(s3zip.read_entry, M.BUCKET, ZIP, es[base.format("meta") + ".pkl"], cd["shift"])
        except KeyError:
            return r, None, None
        return r, jpg, meta

    with ThreadPoolExecutor(16) as ex:
        for r, jpg, meta in ex.map(fetch, sel.itertuples()):
            if jpg is None:
                wr.skip("missing in zip")
                continue
            m = pickle.loads(meta, encoding="latin1")
            if m.get("handPose") is None or m.get("objRot") is None:
                wr.skip("untracked")
                continue
            pose = np.asarray(m["handPose"], np.float64).ravel()
            hv = mano(np.asarray(m["handBeta"], np.float64)[None], pose[None, :3], pose[None, 3:48],
                      np.asarray(m["handTrans"], np.float64)[None])[0] * FLIP
            R = common.aa_to_R(np.asarray(m["objRot"], np.float64).ravel()[None])[0]
            t = np.asarray(m["objTrans"], np.float64).ravel()
            P = np.concatenate([np.diag(FLIP) @ R, (FLIP * t)[:, None]], 1)
            name = m["objName"]
            V0, F0 = ycb_mesh(a.data, name)
            ov = V0 @ P[:, :3].T + P[:, 3]
            img = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
            key = f"ho3d__{r.seq.replace('/', '__')}__{int(r.frame):06d}"
            wr.emit(key, r.split, img, np.asarray(m["camMat"], np.float64), hv, mano.faces, "right", ov, F0, P,
                    {"ycb": YCB_ID[name]}, joints=M.mano_joints(mano, hv),
                    max_side=a.max_side,
                    row={"dataset": "ho3d", "seq": r.seq, "frame": int(r.frame), "kind": r.kind,
                         "grasp_obj": name, "min_sd_mm": r.min_sd_mm, "pen_max_mm": r.pen_max_mm,
                         "contact": bool(r.contact), "view": 0})
    df = wr.close()
    return tag, len(df), wr.skips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-prefix", default="train/m3_ho3d_v1")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--approach-frac", type=float, default=0.3)
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--groups", type=int, default=32, help="sequence groups (one shard family each)")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--max-frames", type=int, default=0, help="test: random N selected frames in total")
    ap.add_argument("--work", default="/tmp/m3_ho3d")
    ap.add_argument("--cd-cache", default="/tmp/m3_ho3d_cd.pkl")
    ap.add_argument("--dry", action="store_true", help="keep shards local, no upload")
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    sel = M.select_frames(s3, "ho3d", split_of, a.stride, a.approach_frac, a.approach_mm)
    if a.max_frames:
        sel = sel.sample(a.max_frames, random_state=0).sort_values(["seq", "frame"])
    print(sel.groupby(["split", "kind"]).size().to_string(), flush=True)
    central_dir(a.cd_cache)
    seqs = sorted(sel.seq.unique())
    grp = {q: i % a.groups for i, q in enumerate(seqs)}
    jobs = [(f"g{g:02d}", s, a) for g, s in sel.groupby(sel.seq.map(grp))]
    with Pool(min(a.workers, len(jobs))) as pool:
        for tag, n, sk in pool.imap_unordered(process, jobs):
            print(f"{tag}: {n} samples, skipped {sk}", flush=True)
    if not a.dry:
        idx, summ = M.merge_index(s3, a.out_prefix)
        print(pd.Series(summ["pass"]).to_string(), summ["skipped"], len(idx))


if __name__ == "__main__":
    main()
