"""Unseen-object test set: OakInk-Image v2 -> B0 sample contract (scripts/m3/m3_common.py), split "val" only.

None of OakInk's 100 objects (household items, tools, toys; 32 categories) is in any training set of ours (DexYCB /
HO3D YCB, HOI4D, ARCTIC), so this measures open-vocabulary generalization. Frames: grounded clean contact frames of
s3://xray-hands/eval/oakink/grounded_v1/original_pen2_gap2 (penetration <= 2 mm, contact gap <= 2 mm, no annotation
jitter), --per-obj frames per object from different sequences, each in one random camera of the four that have it.
Labels (oakink oikit oi_image.py): hand_v/<frame>.pkl (778,3) MANO vertices in the camera frame (m, right hand),
obj_transf (4,4) object -> camera, cam_intr; camera id c -> image {north_east, south_east, north_west, south_west}_color.
Objects: image/obj.zip (<oid>.obj|ply; millimetres when the extent > 5). In handover sequences the other person's hand
(when annotated in that camera) is an occluder of the label maps.
Images come from the multi-disk image archive by range requests (splitzip.py), annotations from anno_v2_1.zip.

    PYTHONPATH=.:$EVAL python scripts/m3/build_oakink.py --data DATA --out-prefix train/m3_oakink_v1
DATA holds mano/mano_v1_2/models.
"""
import argparse
import io
import json
import pickle
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import m3_common as M  # noqa: E402
import splitzip  # noqa: E402

ANNO = "raw/oakink_v1/image/anno_v2_1.zip"
OBJS = "raw/oakink_v1/image/obj.zip"
IMG = [f"raw/oakink_v1/image/stream_zipped/oakink_image_v2.z{i:02d}" for i in range(1, 11)] + \
      ["raw/oakink_v1/image/stream_zipped/oakink_image_v2.zip"]
CAMS = ["north_east", "south_east", "north_west", "south_west"]


def select(s3, per_obj, seed):
    g = M.s3_parquet(s3, "eval/oakink/grounded_v1/original_pen2_gap2/index.parquet")
    g = g[g.contact & g.grounded & ~g.unresolved]
    rng = np.random.default_rng(seed)
    out = []
    for oid, go in g.groupby("object"):
        seqs = go.seq.unique()
        for q in rng.permutation(seqs)[:per_obj]:
            gq = go[go.seq == q]
            out.append(gq.iloc[int(rng.integers(len(gq)))])
    return pd.DataFrame(out).reset_index(drop=True)


def load_objects(s3):
    import trimesh
    z = zipfile.ZipFile(io.BytesIO(s3.get_object(Bucket=M.BUCKET, Key=OBJS)["Body"].read()))
    out = {}
    for n in z.namelist():
        stem, ext = Path(n).stem, Path(n).suffix
        if ext not in (".obj", ".ply") or stem in out:
            continue
        m = trimesh.load(io.BytesIO(z.read(n)), file_type=ext[1:], process=False, force="mesh")
        V = np.asarray(m.vertices, np.float64)
        if np.ptp(V, 0).max() > 5.0:
            V = V / 1000.0
        out[stem] = (V, np.asarray(m.faces, np.int64))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-prefix", default="train/m3_oakink_v1")
    ap.add_argument("--per-obj", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--work", default="/tmp/m3_oakink")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import boto3
    from PIL import Image
    from hoiaudit import s3zip
    from hoiaudit.sources import common
    common.MANO_DIR = Path(a.data) / "mano" / "mano_v1_2" / "models"
    mano = common.mano("right", True)
    s3 = boto3.client("s3")
    sel = select(s3, a.per_obj, a.seed)
    print(len(sel), "frames,", sel.object.nunique(), "objects,", sel.seq.nunique(), "sequences", flush=True)
    za = s3zip.central_dir(M.BUCKET, ANNO)
    ea = {e["name"]: e for e in za["entries"]}
    cams = {}
    for seq, sbj, frame, cam in json.loads(s3zip.read_entry(M.BUCKET, ANNO, ea["anno/seq_all.json"], 0)):
        cams.setdefault((seq, int(sbj), int(frame)), []).append(int(cam))
    zi = splitzip.central_dir(M.BUCKET, IMG)
    ei = {e["name"]: e for e in zi["entries"]}
    objs = load_objects(s3)
    rng = np.random.default_rng(a.seed + 1)
    wr = M.Writer(s3, a.out_prefix, "g00", a.work, dry=a.dry)

    def anno(kind, seq, sbj, frame, cam):
        e = ea.get(f"anno/{kind}/{seq.replace('/', '__')}__{sbj}__{frame}__{cam}.pkl")
        return None if e is None else pickle.loads(M.retry(s3zip.read_entry, M.BUCKET, ANNO, e, 0))

    jobs = []
    for r in sel.itertuples():
        sbj = int(r.hand[3:])
        cs = sorted(cams.get((r.seq, sbj, int(r.frame)), []))
        if cs:
            jobs.append((r, sbj, int(rng.choice(cs))))
        else:
            wr.skip("no camera")

    def fetch(j):
        r, sbj, cam = j
        f = int(r.frame)
        hv, T, K = (anno(k, r.seq, sbj, f, cam) for k in ("hand_v", "obj_transf", "cam_intr"))
        other = anno("hand_v", r.seq, 1 - sbj, f, cam)
        e = ei.get(f"stream_release_v2/{r.seq}/{CAMS[cam]}_color_{f}.png")
        img = None if e is None else M.retry(splitzip.read, M.BUCKET, zi, e)
        return r, sbj, cam, hv, T, K, other, img

    with ThreadPoolExecutor(16) as ex:
        for r, sbj, cam, hv, T, K, other, img in ex.map(fetch, jobs):
            if img is None or hv is None or T is None or K is None:
                wr.skip("missing image or annotation")
                continue
            hv = np.asarray(hv, np.float64)
            T = np.asarray(T, np.float64)
            V0, F0 = objs[r.object]
            P = T[:3]
            ov = V0 @ P[:, :3].T + P[:, 3]
            occ = [(np.asarray(other, np.float64), mano.faces)] if other is not None else []
            key = f"oakink__{r.seq.replace('/', '__')}__{sbj}__{int(r.frame):06d}__{cam}"
            im = np.asarray(Image.open(io.BytesIO(img)).convert("RGB"))
            wr.emit(key, "val", im, np.asarray(K, np.float64), hv, mano.faces, "right", ov, F0, P,
                    {"obj_v": V0, "obj_f": F0}, occluders=occ, joints=M.mano_joints(mano, hv), max_side=a.max_side,
                    row={"dataset": "oakink", "seq": r.seq, "frame": int(r.frame), "kind": "contact",
                         "grasp_obj": r.object, "min_sd_mm": r.min_sd_mm, "pen_max_mm": r.pen_max_mm,
                         "contact": True, "view": cam, "sbj": sbj})
    df = wr.close()
    print(len(df), "samples, skipped", wr.skips, flush=True)
    if not a.dry:
        idx, summ = M.merge_index(s3, a.out_prefix)
        print(pd.Series(summ["pass"]).to_string(), summ["skipped"], len(idx))


if __name__ == "__main__":
    main()
