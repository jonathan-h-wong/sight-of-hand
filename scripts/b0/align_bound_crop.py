"""Oracle transform bounds for per-part crop evals (C1, C1-box, ...): how much of the remaining error is a global
transform? CPU; needs the DexYCB data dir (GT meshes) and S3 (val samples).

Input: eval_crop.py / c1hand_box mesh dumps, meshes/<key>__<part>__<mode>__<row>.ply (camera frame, metres), one
file per part. For every (key, mode, row) with both parts, the two meshes are sampled (n/2 points each; part labels
are the files', not an oracle split) and aligned to the GT by trimmed ICP under the same nested families as
scripts/b0/align_bound.py (none, trans, scale, sim, affine on the soup; sim_parts: one similarity per part), each an
oracle bound kept only if it raises soup F@2. Reports F@{1,2,5} per family for soup / hand / object, and the
transform sizes (shift mm, scale %, rotation deg).

    python align_bound_crop.py --meshes dir1 dir2 ... --data /workspace/data --out align_crop.csv
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from align_bound import apply, icp, score, surf, tf_size  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meshes", nargs="+", required=True)
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--modes", default="cascade512,gt512")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    from encode_b0 import Meshes
    from eval_b0 import BUCKET, load_sample_raw
    modes = set(a.modes.split(","))
    files = {}
    for d in map(Path, a.meshes):
        for f in d.glob("*.ply"):
            parts = f.stem.split("__")
            if len(parts) < 7:
                continue
            key, part, mode, row = "__".join(parts[:-3]), parts[-3], parts[-2], parts[-1]
            if mode in modes and part in ("hand", "obj"):
                files.setdefault((key, mode, row), {})[part] = f
    jobs = {k: v for k, v in files.items() if len(v) == 2}
    print(f"{len(jobs)} (key, mode, row) with both parts", flush=True)
    s3 = boto3.client("s3")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx.set_index("key")
    keys = sorted({k for k, _, _ in jobs})
    meshes = Meshes(a.data)
    res = []
    for sh, ks in idx.loc[keys].reset_index().groupby("shard")["key"].apply(list).to_dict().items():
        raw = load_sample_raw(s3, a.prefix, sh, set(ks))
        for key in ks:
            if key not in raw:
                continue
            z = np.load(io.BytesIO(raw[key]["npz"]))
            _, _, _, (hv, hf), (ov, of_) = meshes.soup(z)
            gh, go = surf(hv, hf, a.n // 2, 0) * 1000, surf(ov, of_, a.n // 2, 1) * 1000
            g = np.r_[gh, go]
            for (k2, mode, row), fp in jobs.items():
                if k2 != key:
                    continue
                Ps = []
                for part, seed in (("hand", 2), ("obj", 3)):
                    m = trimesh.load(fp[part], process=False, force="mesh")
                    Ps.append(surf(np.asarray(m.vertices), np.asarray(m.faces), a.n // 2, seed) * 1000)
                P = np.r_[Ps[0], Ps[1]]
                hm = np.r_[np.ones(len(Ps[0]), bool), np.zeros(len(Ps[1]), bool)]
                out = {"key": key, "mode": mode, "row": row}
                score(P, hm, gh, go, out, "none")
                c = P.mean(0)
                for kind in ("trans", "scale", "sim", "affine"):
                    T = icp(P, g, kind)
                    tmp = {}
                    score(apply(T, P), hm, gh, go, tmp, kind)
                    if tmp[f"{kind}/soup_f2"] < out["none/soup_f2"]:
                        T = np.eye(4)
                        score(P, hm, gh, go, tmp, kind)
                    out.update(tmp)
                    out[f"{kind}/shift_mm"], out[f"{kind}/scale_pct"], out[f"{kind}/rot_deg"] = tf_size(T, c)
                Q = P.copy()
                for part, gp in ((hm, gh), (~hm, go)):
                    Tp = icp(P[part], gp, "sim")
                    Q[part] = apply(Tp, P[part])
                    out[f"sim_parts/{'hand' if part[0] else 'obj'}_shift_mm"] = tf_size(Tp, P[part].mean(0))[0]
                tmp = {}
                score(Q, hm, gh, go, tmp, "sim_parts")
                if tmp["sim_parts/soup_f2"] < out["none/soup_f2"]:
                    score(P, hm, gh, go, tmp, "sim_parts")
                out.update(tmp)
                res.append(out)
                print(key, mode, row, f"soup F@2 {out['none/soup_f2']:.2f} -> trans {out['trans/soup_f2']:.2f} "
                      f"sim {out['sim/soup_f2']:.2f} affine {out['affine/soup_f2']:.2f} "
                      f"parts {out['sim_parts/soup_f2']:.2f}", flush=True)
                pd.DataFrame(res).to_csv(a.out, index=False)
    df = pd.DataFrame(res)
    cols = [c for c in df.columns if c.endswith(("soup_f2", "hand_f2", "obj_f2", "shift_mm", "scale_pct", "rot_deg"))]
    print(df.groupby(["row", "mode"])[cols].mean().round(3).T.to_string(), flush=True)


if __name__ == "__main__":
    main()
