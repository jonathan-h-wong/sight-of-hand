"""M3 builder: HOI4D rigid categories -> B0 sample contract (scripts/m3/m3_common.py).

Frames: grounded clean contact hand-frames of s3://xray-hands/eval/hoi4d/grounded_v1 every --stride-th + approach
hand-frames (--approach-frac); only frames whose CAD / annotated-box scale ratio dim_ratio is in [--dim-lo, --dim-hi]
(approach frames: their sequence's median grounded dim_ratio). Val: sequences whose crc32 % 20 == 0.
Labels (sight-of-hand-eval hoiaudit/sources/hoi4d.py): manopth MANO flat_hand_mean=True, poseCoeff/beta/trans, camera
frame; object = rigid CAD (m) at center + Euler 'XYZ' rotation. Intrinsics: camera_params/<ZY...>/intrin.npy.
The other hand (if annotated in that frame) is an occluder.
Everything is read from the raw zips by range requests: align_rgb/image.mp4 (decoded with PyAV), Hand_pose pickles,
objpose json, CAD obj. Images are 1920x1080, downscaled to --max-side.

    PYTHONPATH=.:$EVAL python scripts/m3/build_hoi4d.py --data DATA --out-prefix train/m3_hoi4d_v1 --workers 32
DATA holds mano/mano_v1_2/models.
"""
import argparse
import io
import json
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

Z = {"rgb": "raw/hoi4d/HOI4D_release.zip", "ann": "raw/hoi4d/HOI4D_annotations.zip",
     "hand": "raw/hoi4d/HOI4D_Hand_pose.zip", "cad": "raw/hoi4d/HOI4D_CAD_Model_for_release.zip",
     "cam": "raw/hoi4d/camera_params.zip"}
CLASSES = ['', 'ToyCar', 'Mug', 'Laptop', 'StorageFurniture', 'Bottle', 'Safe', 'Bowl', 'Bucket', 'Scissors', '',
           'Pliers', 'Kettle', 'Knife', 'TrashCan', '', '', 'Lamp', 'Stapler', '', 'Chair']


def split_of(seq):
    return "val" if zlib.crc32(seq.encode()) % 20 == 0 else "train"


class Zips:
    """name -> entry maps of the raw zips (central directories cached locally)."""

    def __init__(self, cache):
        from hoiaudit import s3zip
        self.s3zip, self.cd, self.es = s3zip, {}, {}
        for k, key in Z.items():
            p = Path(cache) / f"{key.split('/')[-1]}.cd.pkl"
            if p.exists():
                cd = pickle.load(open(p, "rb"))
            else:
                cd = M.retry(s3zip.central_dir, M.BUCKET, key)
                if k == "ann":  # 1.8M entries; keep the object poses and the 2D masks (G0) only
                    cd["entries"] = [e for e in cd["entries"] if "/objpose/" in e["name"] or "/2Dseg/" in e["name"]]
                p.parent.mkdir(parents=True, exist_ok=True)
                pickle.dump(cd, open(p, "wb"))
            self.cd[k] = cd
            self.es[k] = {e["name"]: e for e in cd["entries"]}

    def read(self, k, name):
        e = self.es[k].get(name)
        if e is None:
            return None
        return M.retry(self.s3zip.read_entry, M.BUCKET, Z[k], e, self.cd[k]["shift"])


def objpose(raw):
    from scipy.spatial.transform import Rotation
    txt = raw.decode()
    d = json.loads(txt) if txt.lstrip().startswith("{") else eval(txt)  # noqa: S307 (as hoiaudit.sources.hoi4d)
    a = (d.get("dataList") or d.get("objects"))[0]
    c, r = a["center"], a["rotation"]
    R = Rotation.from_euler("XYZ", [r["x"], r["y"], r["z"]]).as_matrix()
    return np.concatenate([R, np.array([[c["x"]], [c["y"]], [c["z"]]], np.float64)], 1)


def decode(mp4, frames):
    import av
    want, out = set(frames), {}
    with av.open(io.BytesIO(mp4)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want:
                out[i] = f.to_ndarray(format="rgb24")
                if len(out) == len(want):
                    break
    return out


def process(args):
    tag, sel, a = args
    import boto3
    import trimesh
    from hoiaudit.sources import common
    common.MANO_DIR = Path(a.data) / "mano" / "mano_v1_2" / "models"
    mano = {s: common.mano(s, True) for s in ("left", "right")}
    s3 = boto3.client("s3")
    zp = Zips(a.cd_cache)
    wr = M.Writer(s3, a.out_prefix, tag, a.work, dry=a.dry)
    intr, cad = {}, {}
    for q, g in sel.groupby("seq"):
        parts = q.split("/")
        cam = parts[0]
        if cam not in intr:
            intr[cam] = np.load(io.BytesIO(zp.read("cam", f"camera_params/{cam}/intrin.npy")))
        cat, n = CLASSES[int(parts[2][1:])], int(parts[3][1:])
        if (cat, n) not in cad:
            raw = None
            for nm in (f"{n:03d}.obj", f"{n}.obj"):
                raw = zp.read("cad", f"HOI4D_CAD_Model_for_release/rigid/{cat}/{nm}")
                if raw is not None:
                    break
            if raw is None:
                cad[(cat, n)] = None
            else:
                m = trimesh.load(io.BytesIO(raw), file_type="obj", process=False, force="mesh")
                cad[(cat, n)] = (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64))
        if cad[(cat, n)] is None:
            for _ in range(len(g)):
                wr.skip("no CAD")
            continue
        V0, F0 = cad[(cat, n)]
        mp4 = zp.read("rgb", f"HOI4D_release/{q}/align_rgb/image.mp4")
        if mp4 is None:
            for _ in range(len(g)):
                wr.skip("no video")
            continue
        imgs = decode(mp4, [int(f) for f in g.frame])
        frames = sorted(set(int(f) for f in g.frame))

        def labels(f):
            hp = {}
            for side in ("right", "left"):
                raw = zp.read("hand", f"Hand_pose/handpose_{side}_hand/{q}/{f}.pickle")
                if raw is not None:
                    hp[side] = pickle.loads(raw, encoding="latin1")
            op = None
            for nm in (f"{f:05d}.json", f"{f}.json"):
                op = zp.read("ann", f"HOI4D_annotations/{q}/objpose/{nm}")
                if op is not None:
                    break
            return f, hp, op

        with ThreadPoolExecutor(8) as ex:
            lab = {f: (hp, op) for f, hp, op in ex.map(labels, frames)}
        for r in g.itertuples():
            f, side = int(r.frame), r.hand
            hp, op = lab[f]
            if f not in imgs or op is None or side not in hp:
                wr.skip("missing image or label")
                continue
            verts = {}
            for s_, d in hp.items():
                pose = np.asarray(d["poseCoeff"], np.float64).ravel()
                verts[s_] = mano[s_](np.asarray(d["beta"], np.float64)[None], pose[None, :3], pose[None, 3:48],
                                     np.asarray(d["trans"], np.float64).ravel()[None])[0]
            P = objpose(op)
            ov = V0 @ P[:, :3].T + P[:, 3]
            hv = verts[side]
            occ = [(verts[s_], mano[s_].faces) for s_ in verts if s_ != side]
            key = f"hoi4d__{q.replace('/', '_')}__{f:05d}__{side[0]}"
            wr.emit(key, r.split, imgs[f], intr[cam], hv, mano[side].faces, side, ov, F0, P,
                    {"obj_v": V0, "obj_f": F0}, occluders=occ, joints=M.mano_joints(mano[side], hv),
                    max_side=a.max_side,
                    row={"dataset": "hoi4d", "seq": q, "frame": f, "kind": r.kind, "grasp_obj": f"{cat}/{n:03d}",
                         "min_sd_mm": r.min_sd_mm, "pen_max_mm": r.pen_max_mm, "contact": bool(r.contact),
                         "view": 0, "dim_ratio": float(r.dim_ratio)})
    df = wr.close()
    return tag, len(df), wr.skips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-prefix", default="train/m3_hoi4d_v1")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--approach-frac", type=float, default=0.3)
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--dim-lo", type=float, default=0.9)
    ap.add_argument("--dim-hi", type=float, default=1.1)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--groups", type=int, default=64)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--work", default="/tmp/m3_hoi4d")
    ap.add_argument("--cd-cache", default="/tmp/m3_hoi4d_cd")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    sel = M.select_frames(s3, "hoi4d", split_of, a.stride, a.approach_frac, a.approach_mm)
    grd = M.s3_parquet(s3, "eval/hoi4d/grounded_v1/original_pen2_gap2/index.parquet")
    med = grd.groupby("seq").dim_ratio.median()
    dr = sel["dim_ratio"] if "dim_ratio" in sel else pd.Series(np.nan, index=sel.index)
    sel["dim_ratio"] = dr.fillna(sel.seq.map(med))
    sel = sel[(sel.dim_ratio >= a.dim_lo) & (sel.dim_ratio <= a.dim_hi)]
    if a.max_frames:
        sel = sel.sample(min(a.max_frames, len(sel)), random_state=0)
    print(sel.groupby(["split", "kind"]).size().to_string(), flush=True)
    Zips(a.cd_cache)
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
