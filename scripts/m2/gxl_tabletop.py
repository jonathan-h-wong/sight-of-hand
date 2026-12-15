"""GraspXL tabletop grasps for the M2 scene builder (synth_scene_build.py --grasps gxl): a contact audit and an index in
the layout the builder reads from m2_forehoi_v1 (clip, uid, split, frame, kind, min_sd_mm, pen_max_mm). CPU.

Source: the GraspXL subset (graspxl_subset.py, s3://xray-hands/train/m2_graspxl_v1/<split>/<size>/<uid>.npz). Only
its "tabletop/*" grasps: 100-frame MANO motions where the object starts resting on z = 0 and the hand comes from
above. GraspXL simulated them against a collision shape that is not always the visual mesh (an object can rise with
the hand 1-3 cm away from the mesh we render), so each grasp is audited on the visual mesh, with the same hoiaudit
metrics as forehoi_build.py (hand in the object frame, signed distance, mm):
  contact frame   min signed distance <= --gap-mm (2) and max penetration <= --pen-mm (1)
  approach frame  min signed distance in (gap, --approach-mm (60)], penetration <= pen
  lifted frame    object's lowest point > --lift-mm (3) above its rest height
A grasp is kept only if
  - every frame: penetration <= --pen-max-mm (5) and the hand's lowest point >= -2 mm (never through the table),
  - in >= --held-frac (0.8) of its last --end-frames (10) frames (the closed grip; GraspXL's tabletop motions end as
    the lift starts, 0-2 cm up) the hand is within --held-mm (3) of the visual mesh: the object is visibly held, not
    next to fingers that close on GraspXL's collision shape 1-3 cm away from it,
  - it has >= 3 contact frames.
Per object (split by object id as graspxl_subset.py: train b < 100, val 980 <= b < 990; the E4 test bucket is never
read) the first tabletop grasp, over its sizes in a seeded order, that passes. Frames: --per-clip (10), about 30 %
approach, the rest contact frames spread over the motion (lifted ones included).

    python gxl_tabletop.py --out s3://xray-hands/train/m2_gxltab_v1 --n-train 6000 --n-val 500 --workers 30
    python gxl_tabletop.py --out /tmp/gt --n-train 20 --n-val 0 --workers 4                  (smoke test)
Writes <out>/index.parquet (frames), <out>/clips.parquet (every audited grasp, kept or not, with its metrics).
"""
import argparse
import hashlib
import io
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GXL = "s3://xray-hands/train/m2_graspxl_v1"
_W = {}


def npz_key(split, size, uid):
    return f"{GXL}/{split}/{size}/{uid}.npz"


def read_s3(uri):
    import boto3
    if "s3" not in _W:
        _W["s3"] = boto3.client("s3")
    b, k = uri[5:].split("/", 1)
    return _W["s3"].get_object(Bucket=b, Key=k)["Body"].read()


def load_grasp(z, g):
    """Hand verts, joints, object R / t (GraspXL world, z-up, metres) of grasp g, its true length."""
    T = int(z["frames"][g])
    mano = _W["mano"]
    Vh = mano(np.zeros(10), z["hand_rot"][g, :T].astype(np.float64), z["hand_pose"][g, :T].astype(np.float64),
              z["hand_trans"][g, :T].astype(np.float64))
    return Vh, aa_to_R(z["obj_rot"][g, :T]), np.asarray(z["obj_trans"][g, :T], np.float64), T


def aa_to_R(aa):
    try:
        from hoiaudit.sources.common import aa_to_R as f
    except ImportError:
        from mano_np import _rod as f
    return f(np.asarray(aa, np.float64))


def mesh_of(z):
    import trimesh
    om = trimesh.load(io.BytesIO(z["obj"].tobytes()), file_type="obj", process=False, force="mesh")
    return om, np.asarray(om.vertices, np.float64), np.asarray(om.faces, np.int64)


def audit(z, g, om, V0, F0):
    """Per-frame metrics of grasp g on the visual mesh."""
    Vh, Ro, to, T = load_grasp(z, g)
    hand_obj = np.einsum("nij,nvi->nvj", Ro, Vh - to[:, None]) * 1000.0  # object frame, mm
    try:
        from hoiaudit import metrics as M
        pm = M.penetration_metrics(_W["hs"], hand_obj, [M.Part(V0 * 1000.0, F0)], None)
        min_sd, pen = np.asarray(pm["min_sd_mm"], float), np.asarray(pm["pen_max_mm"], float)
        far = min_sd >= M.PAD_MM - 1e-6
    except ImportError:  # local smoke test: trimesh (slow; sign unreliable on open meshes)
        import trimesh
        sd = np.stack([trimesh.proximity.signed_distance(om, h / 1000.0) for h in hand_obj]) * 1000.0
        min_sd, pen = -sd.max(1), np.clip(sd.max(1), 0, None)
        far = np.zeros(T, bool)
    if far.any():
        import trimesh
        from scipy.spatial import cKDTree
        tree = cKDTree(trimesh.sample.sample_surface(om, 20000, seed=0)[0] * 1000.0)
        for f in np.nonzero(far)[0]:
            min_sd[f] = max(min_sd[f], float(tree.query(hand_obj[f])[0].min()))
    ob = np.array([(V0 @ Ro[f].T + to[f])[:, 2].min() for f in range(T)])
    lift = (ob - ob[0]) * 1000.0
    hand_low = (Vh[:, :, 2].min(1) - ob[0]) * 1000.0
    return min_sd, pen, lift, hand_low


def work(job):
    uid, split, sizes = job
    cfg = _W["cfg"]
    rng = np.random.default_rng(int(hashlib.md5(f"{cfg['seed']}/{uid}".encode()).hexdigest()[:8], 16))
    stats = []
    try:
        for size in rng.permutation(sizes):
            z = np.load(io.BytesIO(read_s3(npz_key(split, size, uid))))
            om, V0, F0 = mesh_of(z)
            for g in [i for i, s in enumerate(z["src"]) if str(s).startswith("tabletop")]:
                t0 = time.time()
                min_sd, pen, lift, hand_low = audit(z, g, om, V0, F0)
                lifted = lift > cfg["lift_mm"]
                end = slice(len(lift) - cfg["end_frames"], len(lift))  # the closed grip (the motion ends as it lifts)
                held = float((min_sd[end] <= cfg["held_mm"]).mean())
                contact = np.nonzero((min_sd <= cfg["gap_mm"]) & (pen <= cfg["pen_mm"]))[0]
                approach = np.nonzero((min_sd > cfg["gap_mm"]) & (min_sd <= cfg["approach_mm"]) &
                                      (pen <= cfg["pen_mm"]))[0]
                why = ("pen" if pen.max() > cfg["pen_max_mm"] else "table" if hand_low.min() < -2.0 else
                       "notheld" if held < cfg["held_frac"] else
                       "nocontact" if len(contact) < 3 else "")
                st = {"uid": uid, "split": split, "size": str(size), "grasp": int(g), "T": len(lift),
                      "pen_max": float(pen.max()), "hand_low_min": float(hand_low.min()),
                      "lift_max": float(lift.max()), "n_lifted": int(lifted.sum()), "held_frac": held,
                      "n_contact": int(len(contact)), "n_approach": int(len(approach)),
                      "gap_end_med": float(np.median(min_sd[end])),
                      "why": why, "keep": why == "", "t": time.time() - t0}
                stats.append(st)
                if why:
                    continue
                n = cfg["per_clip"]
                na = min(len(approach), int(round(n * 0.3)))
                pick = list(rng.choice(approach, na, replace=False)) if na else []
                rest = n - na
                cs = contact[np.linspace(0, len(contact) - 1, min(rest, len(contact))).round().astype(int)]
                pick += list(dict.fromkeys(cs.tolist()))
                clip = f"{size}_{uid}_t{g}"
                rows = [{"clip": clip, "uid": uid, "split": split, "size": str(size), "grasp": int(g),
                         "frame": int(f), "kind": "contact" if f in set(contact.tolist()) else "approach",
                         "min_sd_mm": float(min_sd[f]), "pen_max_mm": float(pen[f]), "lift_mm": float(lift[f]),
                         "contact": bool(f in set(contact.tolist()))} for f in sorted(set(int(x) for x in pick))]
                return rows, stats
        return [], stats
    except Exception as e:
        import traceback
        return [], stats + [{"uid": uid, "split": split, "why": "error", "keep": False,
                             "error": (repr(e) + traceback.format_exc()[-300:])[:500]}]


def _winit(mano_dir, cfg):
    try:
        from hoiaudit.sources import common
        from hoiaudit import metrics as M
        common.MANO_DIR = Path(mano_dir)
        m = common.mano("right", False)
        _W["hs"] = M.HandSurface(np.asarray(m.faces))
    except ImportError:
        import mano_np
        m = mano_np.Mano(mano_dir, "right")
    _W.update(mano=m, cfg=cfg)


def main():
    import forehoi_build as FB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mano-dir", default="/workspace/data/mano/mano_v1_2/models")
    ap.add_argument("--n-train", type=int, default=6000, help="objects audited (train)")
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per-clip", type=int, default=10)
    ap.add_argument("--gap-mm", type=float, default=2.0)
    ap.add_argument("--pen-mm", type=float, default=1.0)
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--lift-mm", type=float, default=3.0)
    ap.add_argument("--held-mm", type=float, default=3.0)
    ap.add_argument("--held-frac", type=float, default=0.8)
    ap.add_argument("--end-frames", type=int, default=10)
    ap.add_argument("--pen-max-mm", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    man = pd.read_parquet(io.BytesIO(read_s3(f"{GXL}/manifest.parquet")))
    man = man[(man.n_tabletop > 0) & man.split.isin(["train", "val"])]  # never the E4 test bucket
    jobs = []
    for sp, n in (("train", a.n_train), ("val", a.n_val)):
        by = man[man.split == sp].groupby("uid")["size"].apply(sorted)
        uids = sorted(by.index, key=lambda u: hashlib.md5(f"{a.seed}:{u}".encode()).hexdigest())[:n]
        jobs += [(u, sp, by[u]) for u in uids]
    print(f"{len(jobs)} objects to audit", flush=True)
    cfg = {k: getattr(a, k) for k in ("per_clip", "gap_mm", "pen_mm", "approach_mm", "lift_mm", "held_mm",
                                      "held_frac", "end_frames", "pen_max_mm", "seed")}
    rows, stats, t0 = [], [], time.time()
    with get_context("spawn").Pool(a.workers, initializer=_winit, initargs=(a.mano_dir, cfg), maxtasksperchild=200) as P:
        for i, (r, s) in enumerate(P.imap_unordered(work, jobs, chunksize=2), 1):
            rows += r
            stats += s
            if i % 200 == 0 or i == len(jobs):
                kept = sum(x.get("keep", False) for x in stats)
                print(f"{i}/{len(jobs)} objects, {len(stats)} grasps audited, {kept} kept, "
                      f"{len({x['clip'] for x in rows})} clips, {time.time() - t0:.0f}s", flush=True)
    idx, st = pd.DataFrame(rows), pd.DataFrame(stats)
    FB.write_table(a.out, "index.parquet", idx)
    FB.write_table(a.out, "clips.parquet", st)
    print(st.why.replace("", "kept").value_counts().to_string())
    if len(idx):
        print(idx.groupby(["split", "kind"]).size().to_string())
        print("clips", idx.groupby("split")["clip"].nunique().to_dict())


if __name__ == "__main__":
    main()
