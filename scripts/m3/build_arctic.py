"""M3 builder: ARCTIC -> B0 sample contract (scripts/m3/m3_common.py). One sample per selected hand-frame and view.

Frames: grounded clean contact hand-frames of s3://xray-hands/eval/arctic/grounded_v1 every --stride-th per (seq, hand) +
approach hand-frames (--approach-frac). Subjects: s05 is held out of everything (E2 eval set, docs/m3_training_plan.md),
s10 is val, the rest train. Each hand-frame gets one view drawn (seeded per key) from the 8 allocentric cameras and the
egocentric camera, the egocentric one with weight --ego-weight (allocentric 1 each).
Labels (sight-of-hand-eval hoiaudit/sources/arctic.py): smplx MANO (flat_hand_mean=False), world frame, metres; object
template (mm) articulated by its hinge angle, pose (axis-angle, mm) -> world. Cameras (meta/misc.json): allocentric
world2cam + K per subject (metres); egocentric per-frame R_k_cam_np / T_k_cam_np + intrinsics + dist8 (OpenCV rational
model): the image is undistorted with cv2.undistort to a pinhole image with the same K. Image index = the grounded
table's image_frame (mocap frame + misc.json ioi_offset). The other hand is an occluder in the label map.
Images: raw/arctic/unpacked/arctic_data/data/images/<sid>/<seq>.tar (uncompressed, ~2.3 GB, no index): the member
headers are scanned with 512-byte range requests (cached at s3://xray-hands/work/m3/arctic_taridx/) and only the
selected members are read. Full images (2800x2000) are downscaled to --max-side.

    PYTHONPATH=.:$EVAL python scripts/m3/build_arctic.py --data DATA --out-prefix train/m3_arctic_v1 --workers 32
DATA holds mano/mano_v1_2/models and arctic/{meta,raw_seqs} (raw/arctic/data/{meta,raw_seqs}.zip unzipped).
"""
import argparse
import io
import json
import os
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

IMG = "raw/arctic/unpacked/arctic_data/data/images/{sid}/{seq}.tar"
TARIDX = "work/m3/arctic_taridx/{sid}__{seq}.parquet"
HELD = {"s05"}
VAL = {"s10"}


def split_of(seq):
    sid = seq.split("/")[0]
    return None if sid in HELD else "val" if sid in VAL else "train"


def scan_tar(s3, key):
    """Member name -> (data offset, size) of an uncompressed tar on S3, by walking its 512-byte headers."""
    out, off, long_name = {}, 0, None
    size_total = s3.head_object(Bucket=M.BUCKET, Key=key)["ContentLength"]
    while off + 512 <= size_total:
        h = M.retry(lambda: s3.get_object(Bucket=M.BUCKET, Key=key, Range=f"bytes={off}-{off + 511}")["Body"].read())
        if h.count(0) == 512:
            break
        name = h[0:100].split(b"\0", 1)[0].decode()
        prefix = h[345:500].split(b"\0", 1)[0].decode() if h[257:262] == b"ustar" else ""
        if prefix:
            name = prefix + "/" + name
        sz = h[124:136].split(b"\0", 1)[0].strip()
        size = int(sz, 8) if sz and sz[0] < 0x80 else int.from_bytes(h[125:136], "big")
        typ = chr(h[156]) if h[156] else "0"
        data = off + 512
        if typ == "L":  # GNU long name: the next member's name is the data
            long_name = s3.get_object(Bucket=M.BUCKET, Key=key, Range=f"bytes={data}-{data + size - 1}")["Body"] \
                .read().split(b"\0", 1)[0].decode()
        elif typ == "x":  # pax header: path= record
            rec = s3.get_object(Bucket=M.BUCKET, Key=key, Range=f"bytes={data}-{data + size - 1}")["Body"].read()
            for ln in rec.decode(errors="replace").split("\n"):
                if " path=" in ln:
                    long_name = ln.split(" path=", 1)[1]
        else:
            if long_name:
                name, long_name = long_name, None
            if typ in "07":
                out[name] = (data, size)
        off = data + (size + 511) // 512 * 512
    return out


def tar_index(s3, sid, seq):
    k = TARIDX.format(sid=sid, seq=seq)
    try:
        d = M.s3_parquet(s3, k)
    except s3.exceptions.NoSuchKey:
        idx = scan_tar(s3, IMG.format(sid=sid, seq=seq))
        d = pd.DataFrame({"name": list(idx), "offset": [v[0] for v in idx.values()], "size": [v[1] for v in idx.values()]})
        b = io.BytesIO()
        d.to_parquet(b)
        s3.put_object(Bucket=M.BUCKET, Key=k, Body=b.getvalue())
    return {n.split(f"/{seq.split('/')[-1]}/", 1)[-1]: (o, s) for n, o, s in zip(d["name"], d["offset"], d["size"])}


class Seq:
    """One ARCTIC sequence's labels: per-frame hand vertices (both sides, world m), object mesh + pose, cameras."""

    def __init__(self, data, misc, sid, seq, mano):
        from hoiaudit.metrics import Articulated
        from hoiaudit.sources.common import aa_to_R, load_mesh
        root = Path(data) / "arctic"
        base = root / "raw_seqs" / sid / seq
        m = np.load(f"{base}.mano.npy", allow_pickle=True).item()
        self.o = np.load(f"{base}.object.npy", allow_pickle=True)
        self.ego = np.load(f"{base}.egocam.dist.npy", allow_pickle=True).item()
        self.hands = {s: m[s] for s in ("left", "right")}
        self.mano = mano
        obj = seq.split("_")[0]
        d = root / "meta" / "object_vtemplates" / obj
        V, F = load_mesh(d / "mesh.obj")
        # parts.json holds a part id per vertex: 0 = top (the hinged part; its vertices match top.obj), 1 = bottom.
        # hoiaudit.sources.arctic reads it as a bool "top" flag, i.e. inverted: the bottom then swings by the angle.
        self.art = Articulated(V, F, np.array(json.load(open(d / "parts.json"))) == 0)
        self.obj = obj
        self.aa_to_R = aa_to_R
        self.misc = misc[sid]

    def hand(self, side, f):
        h = self.hands[side]
        return self.mano[side](h["shape"], h["rot"][f:f + 1], h["pose"][f:f + 1], h["trans"][f:f + 1])[0]

    def object(self, f):
        """-> (V0 object frame m, F, R, t world m)."""
        V, F = self.art.mesh_at(float(self.o[f, 0]))
        R = self.aa_to_R(self.o[f:f + 1, 1:4].astype(np.float64))[0]
        return V / 1000.0, F, R, self.o[f, 4:7].astype(np.float64) / 1000.0

    def camera(self, view, f):
        """-> (K, world2cam 4x4, dist or None)."""
        if view == 0:
            T = np.eye(4)
            T[:3, :3] = self.ego["R_k_cam_np"][f]
            T[:3, 3] = self.ego["T_k_cam_np"][f].ravel()
            return np.asarray(self.ego["intrinsics"], np.float64), T, np.asarray(self.ego["dist8"], np.float64)
        return (np.asarray(self.misc["intris_mat"][view - 1], np.float64),
                np.asarray(self.misc["world2cam"][view - 1], np.float64), None)


def process(args):
    tag, sel, a = args
    import boto3
    import cv2
    from PIL import Image
    from hoiaudit.sources import common
    common.MANO_DIR = Path(a.data) / "mano" / "mano_v1_2" / "models"
    mano = {s: common.mano(s, False) for s in ("left", "right")}
    misc = json.load(open(Path(a.data) / "arctic" / "meta" / "misc.json"))
    s3 = boto3.client("s3")
    wr = M.Writer(s3, a.out_prefix, tag, a.work, dry=a.dry)
    seqs = sorted(sel.seq.unique())
    with ThreadPoolExecutor(8) as ex:  # header scans of the group's tars, concurrently
        tidx = dict(zip(seqs, ex.map(lambda q: tar_index(s3, *q.split("/")), seqs)))
    for q, g in sel.groupby("seq"):
        sid, seq = q.split("/")
        S = Seq(a.data, misc, sid, seq, mano)
        key_img = IMG.format(sid=sid, seq=seq)

        def fetch(r):
            name = f"{int(r.view)}/{int(r.image_frame):05d}.jpg"
            if name not in tidx[q]:
                return r, None
            o, n = tidx[q][name]
            return r, M.retry(lambda: s3.get_object(Bucket=M.BUCKET, Key=key_img, Range=f"bytes={o}-{o + n - 1}")["Body"].read())

        with ThreadPoolExecutor(8) as ex:
            for r, jpg in ex.map(fetch, g.itertuples()):
                if jpg is None:
                    wr.skip("image missing")
                    continue
                f, side, view = int(r.frame), r.hand, int(r.view)
                K, T, dist = S.camera(view, f)
                img = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
                if dist is not None:
                    img = cv2.undistort(img, K, dist)
                cam = lambda X: X @ T[:3, :3].T + T[:3, 3]  # noqa: E731
                hv = cam(S.hand(side, f))
                oth = cam(S.hand("left" if side == "right" else "right", f))
                V0, F0, R, t = S.object(f)
                P = np.concatenate([T[:3, :3] @ R, (T[:3, :3] @ t + T[:3, 3])[:, None]], 1)
                ov = V0 @ P[:, :3].T + P[:, 3]
                key = f"arctic__{sid}__{seq}__{view}__{f:05d}__{side[0]}"
                wr.emit(key, r.split, img, K, hv, mano[side].faces, side, ov, F0, P, {"obj_v": V0, "obj_f": F0},
                        occluders=[(oth, mano["left" if side == "right" else "right"].faces)],
                        joints=M.mano_joints(mano[side], hv), max_side=a.max_side,
                        row={"dataset": "arctic", "seq": q, "frame": f, "kind": r.kind, "grasp_obj": S.obj,
                             "min_sd_mm": r.min_sd_mm, "pen_max_mm": r.pen_max_mm, "contact": bool(r.contact),
                             "view": view, "ego": view == 0, "obj_angle_rad": float(S.o[f, 0])})
    df = wr.close()
    return tag, len(df), wr.skips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-prefix", default="train/m3_arctic_v1")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--approach-frac", type=float, default=0.3)
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--ego-weight", type=float, default=2.0)
    ap.add_argument("--views", default="0,1,2,3,4,5,6,7,8")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--groups", type=int, default=64)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--max-frames", type=int, default=0, help="test: random N selected hand-frames in total")
    ap.add_argument("--seqs", help="test: comma-separated sXX/<seq> to keep")
    ap.add_argument("--work", default="/tmp/m3_arctic")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--e2", action="store_true", help="the E2 eval set instead: held-out subject s05, egocentric view "
                    "only, split 'test', every --val-stride-th contact frame (+ approach)")
    ap.add_argument("--val-stride", type=int, default=8)
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    sp = split_of
    if a.e2:
        sp = lambda q: "test" if q.split("/")[0] in HELD else None  # noqa: E731
        a.views, a.out_prefix = "0", a.out_prefix if a.out_prefix != "train/m3_arctic_v1" else "eval/m3_e2_arctic_s05_ego_v1"
    sel = M.select_frames(s3, "arctic", sp, a.stride, a.approach_frac, a.approach_mm, val_stride=a.val_stride)
    if a.seqs:
        sel = sel[sel.seq.isin(a.seqs.split(","))]
    if a.max_frames:
        sel = sel.sample(min(a.max_frames, len(sel)), random_state=0)
    # image index: the grounded table carries image_frame; approach rows (audit table) get mocap frame + ioi_offset
    misc = json.load(open(Path(a.data) / "arctic" / "meta" / "misc.json"))
    sel["image_frame"] = sel.frame + sel.seq.str[:3].map(lambda s: int(misc[s]["ioi_offset"]))
    views = [int(v) for v in a.views.split(",")]
    w = np.array([a.ego_weight if v == 0 else 1.0 for v in views])
    sel["view"] = [views[np.random.default_rng(zlib.crc32(f"{q}|{h}|{f}".encode())).choice(len(views), p=w / w.sum())]
                   for q, h, f in zip(sel.seq, sel.hand, sel.frame)]
    print(sel.groupby(["split", "kind"]).size().to_string(), "\nego share", round(float((sel.view == 0).mean()), 3),
          flush=True)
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
