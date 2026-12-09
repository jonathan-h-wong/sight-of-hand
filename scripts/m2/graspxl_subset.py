"""GraspXL (MANO) subset for M2 training: object meshes + every grasp of each selected object, one npz per object.

Reads the GraspXL archives in s3://xray-hands/raw/graspxl/ (object_dataset.zip, mano_tabletop.zip, mano_dataset_1..3
as .zip.part00 + .part01, joined like `cat`) with S3 range reads: only the selected members are fetched, the archives
are never downloaded whole. Every object a grasp archive references is in object_dataset.zip (checked: 316,354
tabletop and 437,980 mano_dataset_1 objects, all present), so objaverse_urdf.zip (robot simulation) is not needed.

Split by object, deterministic: b = int(md5(uid)[:8], 16) % 1000
  test  b >= 990 (1%: GraspXL held-out evaluation, E4; never train on it)
  val   980 <= b < 990 (1%)
  train b < --train-permil (default 100 = 10%)
Grasp files (100-frame approach + grasp motions, MANO mean shape: no betas):
  {"right_hand": {trans (T,3), rot (T,3), pose (T,45)}, "<uid>": {trans (T,3), rot (T,3)}}
Output <out>/<split>/<size>/<uid>.npz:
  obj (uint8: the .obj file bytes, unmodified), hand_trans, hand_rot, hand_pose, obj_trans, obj_rot (n, T, .),
  frames (n,): each grasp's true length (sources differ: tabletop 100, mano_dataset 155; shorter grasps are padded to T
  by repeating their last frame), src (n,): source member ("tabletop/mano_0", "d1/3", ...).
  <out>/manifest.parquet: uid, size, split, bucket, n_grasps, n_tabletop, n_dropped, mesh_bytes, frames_min/max.

    python scripts/m2/graspxl_subset.py --out s3://xray-hands/train/m2_graspxl_v1 --workers 48
    python scripts/m2/graspxl_subset.py --out /tmp/gxl --limit 20      (local smoke test)
"""
import argparse
import hashlib
import io
import struct
import time
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "xray-hands"
RAW = "raw/graspxl/"
ARCHIVES = {"obj": ["object_dataset.zip"], "tabletop": ["mano_tabletop.zip"],
            **{f"d{k}": [f"mano_dataset_{k}.zip.part00", f"mano_dataset_{k}.zip.part01"] for k in (1, 2, 3)}}
_s3 = None


def s3():
    global _s3
    if _s3 is None:
        import boto3
        from botocore.config import Config
        _s3 = boto3.client("s3", config=Config(retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=64))
    return _s3


class S3Cat(io.RawIOBase):
    """Seekable read-only view of S3 objects joined end to end (for zipfile's central directory)."""

    def __init__(self, keys):
        self.keys = keys
        self.sizes = [s3().head_object(Bucket=BUCKET, Key=k)["ContentLength"] for k in keys]
        self.n, self.pos = sum(self.sizes), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, wh=0):
        self.pos = off if wh == 0 else self.pos + off if wh == 1 else self.n + off
        return self.pos

    def readinto(self, b):
        out = read_range(self.keys, self.sizes, self.pos, min(self.pos + len(b), self.n))
        b[:len(out)] = out
        self.pos += len(out)
        return len(out)


def read_range(keys, sizes, lo, hi):
    """Bytes [lo, hi) of the concatenation of keys."""
    out, base = bytearray(), 0
    for k, sz in zip(keys, sizes):
        a, b = max(lo, base), min(hi, base + sz)
        if a < b:
            for t in range(6):  # body reads are not retried by botocore (SSL record errors seen mid-stream)
                try:
                    out += s3().get_object(Bucket=BUCKET, Key=k, Range=f"bytes={a - base}-{b - base - 1}")["Body"].read()
                    break
                except Exception:
                    if t == 5:
                        raise
                    time.sleep(2 ** t)
        base += sz
    return bytes(out)


def member_bytes(keys, sizes, m):
    """One zip member from its central-directory record (offset, compressed size, method): one range read covering
    the local header (its own name/extra lengths) and the data, then inflate."""
    off, csize, method, nlen = m
    raw = read_range(keys, sizes, off, off + 30 + nlen + 1024 + csize)
    sig, = struct.unpack("<I", raw[:4])
    if sig != 0x04034B50:
        raise ValueError("bad local header")
    n, e = struct.unpack("<HH", raw[26:30])
    start = 30 + n + e
    if start + csize > len(raw):
        raw += read_range(keys, sizes, off + len(raw), off + start + csize)
    data = raw[start:start + csize]
    if method == 0:
        return data
    if method == 8:
        return zlib.decompress(data, -15)
    raise ValueError(f"compression method {method}")


def bucket(uid):
    return int(hashlib.md5(uid.encode()).hexdigest()[:8], 16) % 1000


def split_of(b, train_permil):
    return "test" if b >= 990 else "val" if b >= 980 else "train" if b < train_permil else None


def build(job):
    """One object: mesh + all grasps -> npz (S3 or local)."""
    (size, uid, split, b), members, sizes_by_arch, out = job
    obj = None
    grasps, dropped = [], 0
    for arch, name, m in members:
        data = member_bytes([RAW + k for k in ARCHIVES[arch]], sizes_by_arch[arch], m)
        if arch == "obj":
            obj = data
            continue
        g = np.load(io.BytesIO(data), allow_pickle=True).item()
        h, o = g["right_hand"], g[uid]
        src = (f"tabletop/{Path(name).stem}" if arch == "tabletop" else f"{arch}/{Path(name).stem}")
        grasps.append((src, h, o))
    # sources differ in length (tabletop 100 frames, mano_dataset 155): pad each grasp to the longest by repeating its
    # last frame (the final grasp), and keep each grasp's true length in `frames`
    keep = [x for x in grasps if x[1]["pose"].ndim == 2 and len(x[1]["pose"]) == len(x[2]["trans"])]
    dropped = len(grasps) - len(keep)
    T = max((len(h["pose"]) for _, h, _ in keep), default=0)
    pad = lambda v: np.concatenate([v, np.repeat(v[-1:], T - len(v), 0)]) if len(v) < T else v  # noqa: E731
    z = {"obj": np.frombuffer(obj or b"", np.uint8), "src": np.array([s for s, _, _ in keep]),
         "frames": np.array([len(h["pose"]) for _, h, _ in keep], np.int32)}
    for k, key, d in (("trans", "hand_trans", 3), ("rot", "hand_rot", 3), ("pose", "hand_pose", 45)):
        z[key] = np.stack([pad(h[k]) for _, h, _ in keep]).astype(np.float32) if keep else np.zeros((0, T, d), np.float32)
    for k, key in (("trans", "obj_trans"), ("rot", "obj_rot")):
        z[key] = np.stack([pad(o[k]) for _, _, o in keep]).astype(np.float32) if keep else np.zeros((0, T, 3), np.float32)
    buf = io.BytesIO()
    np.savez_compressed(buf, **z)
    rel = f"{split}/{size}/{uid}.npz"
    if out.startswith("s3://"):
        bk, pre = out[5:].split("/", 1)
        s3().put_object(Bucket=bk, Key=f"{pre.rstrip('/')}/{rel}", Body=buf.getvalue())
    else:
        p = Path(out) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(buf.getvalue())
    return {"uid": uid, "size": size, "split": split, "bucket": b, "n_grasps": len(keep),
            "n_tabletop": sum(s.startswith("tabletop") for s, _, _ in keep), "n_dropped": dropped,
            "mesh_bytes": len(obj or b""), "has_mesh": obj is not None, "frames_max": T,
            "frames_min": int(z["frames"].min()) if keep else 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="s3://bucket/prefix or a local dir")
    ap.add_argument("--train-permil", type=int, default=100)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N selected objects (smoke test)")
    a = ap.parse_args()
    t0 = time.time()
    sel, members, sizes_by_arch = {}, defaultdict(list), {}
    for arch, keys in ARCHIVES.items():
        f = S3Cat([RAW + k for k in keys])
        sizes_by_arch[arch] = f.sizes
        z = zipfile.ZipFile(io.BufferedReader(f, 1 << 22))
        n = 0
        for i in z.infolist():
            p = i.filename.strip("/").split("/")
            if arch == "obj":
                ok = len(p) == 4 and p[3].endswith(".obj")
                size, uid = (p[1], p[2]) if ok else (None, None)
            else:
                ok = i.filename.endswith(".npy") and len(p) >= 3
                size, uid = (p[-3], p[-2]) if ok else (None, None)
            if not ok:
                continue
            if arch == "obj":
                b = bucket(uid)
                s = split_of(b, a.train_permil)
                if s is None:
                    continue
                sel[(size, uid)] = (s, b)
            elif (size, uid) not in sel:
                continue
            members[(size, uid)].append((arch, i.filename, (i.header_offset, i.compress_size, i.compress_type,
                                                            len(i.orig_filename.encode()))))
            n += 1
        del z
        print(f"{arch}: {n} members kept, {time.time() - t0:.0f}s", flush=True)
    jobs = [((size, uid, *sel[(size, uid)]), members[(size, uid)], sizes_by_arch, a.out) for size, uid in sorted(sel)]
    print({s: sum(1 for j in jobs if j[0][2] == s) for s in ("train", "val", "test")}, "objects selected", flush=True)
    if a.limit:
        jobs = jobs[:a.limit]
    rows, err = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(build, j): j[0] for j in jobs}
        for n, f in enumerate(as_completed(fut), 1):
            try:
                rows.append(f.result())
            except Exception as e:
                err += 1
                print(f"[error] {fut[f]}: {e!r}", flush=True)
            if n % 1000 == 0:
                print(f"{n}/{len(jobs)} objects, {err} errors, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    df.to_parquet(buf)
    if a.out.startswith("s3://"):
        bk, pre = a.out[5:].split("/", 1)
        s3().put_object(Bucket=bk, Key=f"{pre.rstrip('/')}/manifest.parquet", Body=buf.getvalue())
    else:
        (Path(a.out) / "manifest.parquet").write_bytes(buf.getvalue())
    print(df.groupby("split")[["n_grasps", "n_dropped", "mesh_bytes"]].agg(["count", "sum"]).to_string())
    print(f"done: {len(df)} objects, {err} errors, {time.time() - t0:.0f}s", flush=True)
    if err > max(10, 0.001 * len(jobs)):
        raise SystemExit(f"{err} objects failed")


if __name__ == "__main__":
    main()
