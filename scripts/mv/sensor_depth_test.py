"""Relative hand-object depth from the RealSense depth sensor, on the multi-view test's frames and metric (CPU).

Same 80 DexYCB s0 test contact frames and main camera A as scripts/mv/mv_depth_test.py (pick_frames, build_views).
The sensor's aligned depth of camera A (aligned_depth_to_color_<frame>.png, uint16 mm, colour intrinsics) is
back-projected and scored with front_metric exactly as the generated voxels were: on A's rays, sensor front surface
minus GT front surface per part, relative error = object offset - hand offset (mm, % of hand depth).
Caveat: DexYCB's GT poses were fitted with this depth, so sensor-vs-GT agreement is optimistic.

    python sensor_depth_test.py --shards DIR --index index.parquet --lcd-gt gt.npz --mano-obj MANO_UV_right.obj \\
        --raw s3://xray-hands/raw/dexycb --n 80 --out OUT
"""
import argparse
import glob
import io
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_depth_test as M  # noqa: E402


def extract(job):
    """Stream one subject tarball from S3 and keep the wanted depth PNGs (dict name -> bytes)."""
    url, want = job
    p = subprocess.Popen(["aws", "s3", "cp", "--quiet", url, "-"], stdout=subprocess.PIPE)
    out = {}
    with tarfile.open(fileobj=p.stdout, mode="r|gz") as tf:
        for m in tf:
            if m.name in want:
                out[m.name] = tf.extractfile(m).read()
                if len(out) == len(want):
                    break
    p.kill()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--lcd-gt", required=True)
    ap.add_argument("--mano-obj", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--target-deg", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(a.index)
    sel, pick = M.pick_frames(idx, a.n)
    want = {}
    for r in sel.itertuples():
        subj = r.seq.split("/")[0]
        want.setdefault(subj, set()).add(f"{r.seq}/{r.serial}/aligned_depth_to_color_{int(r.frame):06d}.png")
    with ProcessPoolExecutor(len(want)) as ex:
        got = {}
        for d in ex.map(extract, [(f"{a.raw}/{s}.tar.gz", w) for s, w in sorted(want.items())]):
            got.update(d)
    print(f"depth PNGs: {len(got)} of {sum(map(len, want.values()))}", flush=True)
    data = M.load_frame_views(sorted(glob.glob(f"{a.shards}/test_*.tar")), list(sel.key))
    gt = np.load(a.lcd_gt, allow_pickle=True)
    HF = M.mano_faces(a.mano_obj)
    rows = []
    for fi, (seq, frame) in enumerate(pick):
        d = sel[(sel.seq == seq) & (sel.frame == frame)]
        vs = {r.serial: data[r.key] for r in d.itertuples() if r.key in data and "img" in data[r.key]}
        if len(vs) < 4:
            continue
        A, gA, HA, OA, c, views, _ = M.build_views(vs, gt, a.target_deg)
        name = f"{seq}/{A}/aligned_depth_to_color_{int(frame):06d}.png"
        if name not in got:
            continue
        dep = np.asarray(Image.open(io.BytesIO(got[name]))).astype(np.float64) / 1000.0
        K = vs[A]["K"]
        v, u = np.nonzero(dep > 0)
        z = dep[v, u]
        P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
        fr = M.gt_front(vs[A], HA, OA, HF)
        r = dict(seq=seq, frame=frame, V="sensor", obj=int(vs[A]["ycb"]), r_hand=float(np.linalg.norm(HA.mean(0))))
        lab = vs[A]["lab"]
        r["hole_hand"] = float((dep[lab == 1] == 0).mean())
        r["hole_obj"] = float((dep[lab == 2] == 0).mean())
        r.update(M.front_metric(P, fr))
        rows.append(r)
        print(f"[{fi + 1}/{len(pick)}] " + " ".join(f"{k}={v:.2f}" for k, v in r.items() if isinstance(v, float)), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows_sensor.csv", index=False)
    x = df.rel_depth_pct
    print(f"sensor: n={len(df)} median {x.median():.2f}% mean {x.mean():.2f}% p90 {x.quantile(0.9):.2f}% "
          f"<1% {(x < 1).mean():.2f}  median |mm| {df.rel_depth_mm.abs().median():.1f}  "
          f"holes hand {df.hole_hand.median():.2f} obj {df.hole_obj.median():.2f}", flush=True)


if __name__ == "__main__":
    main()
