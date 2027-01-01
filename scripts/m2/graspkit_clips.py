"""GraspKit grasps -> clips for the M2 scene builder (synth_scene_build.py --grasps gk). CPU (needs graspkit for FK).

Input: graspkit_trial.py output (<trial>/squeeze_<s>/mass_<m>/<name>.npz) and graspkit_prep.py output (<prep>/<name>/
visual.glb, meta.json). A grasp is used if it passed the contact_avoid filter, the motion planner and the simulated lift
(sim_success). Per grasp, the simulated rollout (sim_qpos, sim_obj_pose, every --stride-th control step) becomes a clip:
  hand    MANO (betas 0) from the URDF hand by graspkit_to_mano.UrdfToMano, in this repo's MANO convention
          (MANO(rot, pose + hands_mean) + trans, as hoiaudit.sources.common.mano("right", False) / mano_np.Mano)
  object  rotation (axis-angle) and translation of visual.glb's frame (z-up, metres, resting on z = 0 at step 0)
  forces  per-link PhysX contact force on the object (world frame, N), the links in MANO joint order (LINKS: 16 joints
          + 5 tips) and the object-vs-table force
and is audited as gxl_tabletop.py (hoiaudit penetration metrics of the MANO hand on the visual mesh, mm):
  contact frame   min signed distance <= --gap-mm (2) and penetration <= --pen-mm (3; the sim hand is URDF capsules,
                  MANO skin sits up to a few mm inside the object where the capsules touch it)
  approach frame  min signed distance in (gap, --approach-mm (60)], penetration <= pen
A clip is kept if max penetration <= --pen-max-mm (8), it has >= 3 contact frames and the hand does not pass through
the visual shell (median count of MANO edges crossing it over contact frames <= --max-cross (60)). Frames: --per-clip (10), ~30 %
approach, the rest contact frames spread over the hold and the lift.

Split by object (--val: comma-separated names, or the look-alike groups of trellis_catalog.py whose name is in
--val-groups). Writes <out>/clips/<clip>.npz and <out>/index.parquet (clip, uid, split, frame, kind, min_sd_mm,
pen_max_mm, lift_mm, hand_force_n, n_contact_links), <out>/clips.parquet (every grasp audited, kept or not).

    python graspkit_clips.py --trial out/squeeze_0.5/mass_real --prep prep --out gkclips --mano <MANO dir> --workers 8
"""
import argparse
import io
import json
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

_W = {}


def quat_wxyz_to_R(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.c_[q[:, 1:4], q[:, :1]]).as_matrix()


def visual_mesh(glb):
    import trimesh
    m = trimesh.load(str(glb), force="mesh", process=False)  # scene graph transforms applied
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def _winit(mano_dir, cfg):
    import graspkit_to_mano as GM
    conv = GM.UrdfToMano(mano_dir)
    import mano_np
    mref = mano_np.Mano(mano_dir, "right")
    try:
        from hoiaudit import metrics as M
        _W["hs"] = M.HandSurface(np.asarray(mref.faces))
    except ImportError:
        pass
    f = np.asarray(mref.faces)
    _W["edges"] = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    _W.update(conv=conv, mano=mref, cfg=cfg, GM=GM)


def audit(Vh, Ro, to, V0, F0):
    """Vh (T,778,3) world; object R, t (T); V0/F0 object mesh. Returns min_sd_mm, pen_max_mm per frame."""
    hand_obj = np.einsum("nji,nvj->nvi", Ro, Vh - to[:, None]) * 1000.0  # R^T (v - t): object frame, mm
    from hoiaudit import metrics as M
    pm = M.penetration_metrics(_W["hs"], hand_obj, [M.Part(V0 * 1000.0, F0)], None)
    min_sd, pen = np.asarray(pm["min_sd_mm"], float), np.asarray(pm["pen_max_mm"], float)
    far = min_sd >= M.PAD_MM - 1e-6
    if far.any():
        import trimesh
        from scipy.spatial import cKDTree
        tree = cKDTree(trimesh.sample.sample_surface(trimesh.Trimesh(V0, F0, process=False), 20000, seed=0)[0] * 1000.0)
        for f in np.nonzero(far)[0]:
            min_sd[f] = max(min_sd[f], float(tree.query(hand_obj[f])[0].min()))
    return min_sd, pen


def crossings(Vh, Ro, to, intersector, frames):
    """Per frame: MANO edges that cross the visual surface (a hand passing through a thin shell, which signed distance
    on an open mesh misses). Touching contact gives a few; the fused grasps of the truncated banana hulls gave ~100."""
    E = _W["edges"]
    out = []
    for f in frames:
        P = (Vh[f] - to[f]) @ Ro[f]
        a, b = P[E[:, 0]], P[E[:, 1]]
        d = b - a
        L = np.linalg.norm(d, axis=1)
        loc, ri, _ = intersector.intersects_location(a, d / np.maximum(L, 1e-12)[:, None], multiple_hits=False)
        out.append(int((np.linalg.norm(loc - a[ri], axis=1) < L[ri]).sum()))
    return np.array(out)


def work(job):
    name, split, npz, prep, out = job
    cfg, conv, GM = _W["cfg"], _W["conv"], _W["GM"]
    rows, stats = [], []
    try:
        d = np.load(npz, allow_pickle=False)
        V0, F0 = visual_mesh(Path(prep) / name / "visual.glb")
        import trimesh
        tm = trimesh.Trimesh(V0, F0, process=False)
        isect = tm.ray  # embree when embreex is installed
        ok = np.nonzero(d["filter_ok"] & d["mp_ok"] & d["sim_success"])[0]
        ln = [str(x) for x in d["link_names"]]
        li = [ln.index(n) for n in GM.LINKS]
        ti = ln.index("object_vs_table")
        rng = np.random.default_rng(abs(hash(name)) % (2 ** 31) + cfg["seed"])
        fr = np.arange(0, d["sim_qpos"].shape[1], cfg["stride"])
        for k in ok:
            t0 = time.time()
            q = d["sim_qpos"][k][fr].astype(np.float64)
            p = conv.convert(q)
            rot, pose, trans = p["global_orient"], p["hand_pose"] - _W["mano"].mean[None], p["transl"]
            Vh = _W["mano"](np.zeros(10), rot, pose, trans)
            op = d["sim_obj_pose"][k][fr].astype(np.float64)
            Ro, to = quat_wxyz_to_R(op[:, 3:7]), op[:, :3]
            min_sd, pen = audit(Vh, Ro, to, V0, F0)
            F = d["contact_force"][k][fr].astype(np.float32)
            fl = F[:, li]  # (T, 21, 3) per MANO joint / tip
            fmag = np.linalg.norm(fl, axis=-1)
            hand_f, n_links = fmag.sum(1), (fmag > 0.05).sum(1)
            ob = np.array([(V0 @ Ro[f].T + to[f])[:, 2].min() for f in range(len(fr))])
            lift = (ob - ob[0]) * 1000.0
            hand_low = (Vh[:, :, 2].min(1) - ob[0]) * 1000.0
            contact = np.nonzero((min_sd <= cfg["gap_mm"]) & (pen <= cfg["pen_mm"]))[0]
            approach = np.nonzero((min_sd > cfg["gap_mm"]) & (min_sd <= cfg["approach_mm"]) & (pen <= cfg["pen_mm"]))[0]
            cr = crossings(Vh, Ro, to, isect, contact[::3]) if len(contact) else np.zeros(1, int)
            why = ("pen" if pen.max() > cfg["pen_max_mm"] else "table" if hand_low.min() < -5.0 else
                   "nocontact" if len(contact) < 3 else
                   "fused" if np.median(cr) > cfg["max_cross"] else "")
            clip = f"gk_{name}_k{int(k):03d}"
            stats.append({"clip": clip, "uid": name, "split": split, "grasp": int(k), "T": len(fr),
                          "pen_max": float(pen.max()), "pen_med": float(np.median(pen)), "hand_low_min": float(hand_low.min()),
                          "lift_max": float(lift.max()), "n_contact": int(len(contact)), "n_approach": int(len(approach)),
                          "force_med": float(np.median(hand_f[contact])) if len(contact) else 0.0,
                          "cross_med": float(np.median(cr)), "cross_max": int(cr.max()),
                          "why": why, "keep": why == "", "t": time.time() - t0})
            if why:
                continue
            n = cfg["per_clip"]
            na = min(len(approach), int(round(n * 0.3)))
            pick = list(rng.choice(approach, na, replace=False)) if na else []
            cs = contact[np.linspace(0, len(contact) - 1, min(n - na, len(contact))).round().astype(int)]
            pick = sorted(set(int(x) for x in pick) | set(cs.tolist()))
            cset = set(contact.tolist())
            np.savez_compressed(Path(out) / "clips" / f"{clip}.npz", rot=rot.astype(np.float32),
                                pose=pose.astype(np.float32), trans=trans.astype(np.float32),
                                obj_R=Ro.astype(np.float32), obj_t=to.astype(np.float32),
                                force=fl, force_table=F[:, ti], force_links=np.array(GM.LINKS), step=fr.astype(np.int32),
                                min_sd_mm=min_sd.astype(np.float32), pen_max_mm=pen.astype(np.float32),
                                mass_kg=d["mass_kg"], squeeze=d["squeeze"])
            rows += [{"clip": clip, "uid": name, "split": split, "grasp": int(k), "frame": f,
                      "kind": "contact" if f in cset else "approach", "min_sd_mm": float(min_sd[f]),
                      "pen_max_mm": float(pen[f]), "lift_mm": float(lift[f]), "hand_force_n": float(hand_f[f]),
                      "n_contact_links": int(n_links[f]), "contact": f in cset} for f in pick]
    except Exception as e:
        import traceback
        stats.append({"uid": name, "split": split, "why": "error", "keep": False,
                      "error": (repr(e) + traceback.format_exc()[-400:])[:600]})
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", required=True, help="dir of <name>.npz (one squeeze / mass setting)")
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="local dir (synced to S3 by the job)")
    ap.add_argument("--mano", required=True)
    ap.add_argument("--val", default="", help="object names for val (comma-separated)")
    ap.add_argument("--val-groups", default="", help="trellis_catalog look-alike groups for val (comma-separated)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--per-clip", type=int, default=10)
    ap.add_argument("--gap-mm", type=float, default=2.0)
    ap.add_argument("--pen-mm", type=float, default=3.0)
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--pen-max-mm", type=float, default=8.0)
    ap.add_argument("--max-cross", type=float, default=60, help="reject a clip whose median contact-frame count of MANO "
                    "edges crossing the visual surface is above this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--objects", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    val = set(filter(None, a.val.split(",")))
    if a.val_groups:
        import trellis_catalog as TC
        g = set(a.val_groups.split(","))
        val |= {r["name"] for r in TC.catalog() if r["group"] in g}
    names = sorted(p.stem for p in Path(a.trial).glob("*.npz") if (Path(a.prep) / p.stem / "visual.glb").exists())
    if a.objects:
        names = [n for n in names if n in set(a.objects.split(","))]
    jobs = [(n, "val" if n in val else "train", str(Path(a.trial) / f"{n}.npz"), a.prep, str(out)) for n in names]
    cfg = {k: getattr(a, k) for k in ("stride", "per_clip", "gap_mm", "pen_mm", "approach_mm", "pen_max_mm", "seed",
                                      "max_cross")}
    rows, stats = [], []
    t0 = time.time()
    with get_context("spawn").Pool(min(a.workers, len(jobs)), initializer=_winit, initargs=(a.mano, cfg)) as P:
        for i, (r, s) in enumerate(P.imap_unordered(work, jobs), 1):
            rows += r
            stats += s
            print(f"{i}/{len(jobs)} objects, {len({x['clip'] for x in rows})} clips, {len(rows)} frames, "
                  f"{time.time() - t0:.0f}s", flush=True)
    idx, st = pd.DataFrame(rows), pd.DataFrame(stats)
    idx.to_parquet(out / "index.parquet", index=False)
    st.to_parquet(out / "clips.parquet", index=False)
    summ = {"objects": len(jobs), "grasps": len(st), "kept": int(st.keep.sum()) if len(st) else 0,
            "why": st.why.value_counts().to_dict() if len(st) else {},
            "frames": {f"{a}/{b}": int(n) for (a, b), n in idx.groupby(["split", "kind"]).size().items()} if len(idx) else {},
            "objects_by_split": idx.groupby("split").uid.nunique().to_dict() if len(idx) else {}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
