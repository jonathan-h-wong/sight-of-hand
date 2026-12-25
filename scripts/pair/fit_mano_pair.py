"""Fit MANO to the paired evals' predicted hand meshes and rescore with the fitted hand. GPU (batched fits).

For every frame with saved per-part meshes (eval_pair.py --save-every) in each run: the predicted hand surface
(40K samples of the hand mesh: the part is known, no oracle split) is the target of sight_of_hand.b0.mano_fit.fit_batch
(64 random starts at the mean pose, rigid then pose; no GT used). With the fitted MANO hand (778 vertices):
  hand     F@1/2/5 and chamfer vs the GT hand surface (40K vs 20K samples, as the evals), MPJPE / PA-MPJPE (21 joints)
  raw      the same F-scores for the unfitted predicted hand (same frames: what the MANO projection costs or gains)
  soup     fitted hand + predicted object vs the GT soup; penetration of the 778 fitted vertices into the predicted
           object and into the GT object (max depth mm, share inside; ray parity)
           and fit_to_target F@2 (how well a MANO hand explains the prediction).

    python fit_mano_pair.py --run pinit=DIR --run pair=DIR --meta meta_val.parquet --out mano_pair.csv
"""
import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
sys.path.insert(0, str(ROOT / "scripts" / "pair"))
from sight_of_hand.b0.mano_fit import Mano, fit_batch  # noqa: E402
from sight_of_hand.pair.contact import contact_mask, contact_scores  # noqa: E402


def surf(V, F, n, seed=0):
    return np.asarray(trimesh.Trimesh(V, F, process=False).sample(n, seed=seed))


def pa_mpjpe(P, G):
    """Procrustes-aligned (similarity) mean joint error, same units as the inputs."""
    mp, mg = P.mean(0), G.mean(0)
    p, g = P - mp, G - mg
    U, S, Vt = np.linalg.svd(g.T @ p)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (p ** 2).sum()
    return float(np.linalg.norm(s * p @ R.T - g, axis=1).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="row=dir[@meshrow] (dir holds meshes/<key>__<part>__<row>.ply; @meshrow keeps only that row's files)")
    ap.add_argument("--meta", required=True, help="prep meta_val.parquet (side)")
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save-dir")
    ap.add_argument("--fits-only", action="store_true", help="only fit and save the MANO meshes (--save-dir), no scores: "
                    "the per-frame penetration scores take minutes on large object meshes; the benchmark scores them")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    import torch
    from encode_b0 import Meshes, surface
    from eval_b0 import BUCKET, TAUS_MM, fs, load_sample_raw
    from eval_pair import penetration
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = Path(a.data) / "mano" / "mano_v1_2" / "models"
    manos = {s: Mano(mdir, s).to(dev) for s in ("right", "left")}
    side = pd.read_parquet(a.meta).set_index("key")["side"].astype(str).to_dict()
    runs = dict(r.split("=", 1) for r in a.run)
    preds = {}  # (key, row) -> {part: (V, F)}
    for row, d in runs.items():
        d, _, mrow = d.partition("@")  # row=dir@meshrow: only that row's meshes (dirs holding several rows)
        for f in (Path(d) / "meshes").glob(f"*__{mrow}.ply" if mrow else "*.ply"):
            parts = f.stem.split("__")
            key, part = "__".join(parts[:-2]), parts[-2]
            preds.setdefault((key, row), {})[part] = f
    preds = {k: v for k, v in preds.items() if "hand" in v and "obj" in v and k[0] in side}
    keys = sorted({k for k, _ in preds})
    print(f"{len(preds)} (key, row) with both parts over {len(keys)} frames, rows {sorted(runs)}", flush=True)
    s3 = boto3.client("s3")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx.set_index("key")
    meshes = Meshes(a.data)
    gt = {}
    for sh, ks in idx.loc[keys].reset_index().groupby("shard")["key"].apply(list).to_dict().items():
        raw = load_sample_raw(s3, a.prefix, sh, set(ks))
        for key in ks:
            if key in raw:
                z = np.load(io.BytesIO(raw[key]["npz"]))
                _, _, _, (hv, hf), (ov, of_) = meshes.soup(z)
                gt[key] = (hv, hf, ov, of_)
    jobs = []
    for (key, row), fp in preds.items():
        if key not in gt:
            continue
        mh = trimesh.load(fp["hand"], process=False, force="mesh")
        mo = trimesh.load(fp["obj"], process=False, force="mesh")
        if len(mh.faces) == 0:
            continue
        T = surf(np.asarray(mh.vertices), np.asarray(mh.faces), 16000, 2)
        jobs.append((key, row, side[key], T, (np.asarray(mh.vertices), np.asarray(mh.faces)),
                     (np.asarray(mo.vertices), np.asarray(mo.faces))))
    print(f"{len(jobs)} fits on {dev}", flush=True)
    sd = Path(a.save_dir) if a.save_dir else None
    if sd:
        sd.mkdir(parents=True, exist_ok=True)
    res = []
    for sname in ("right", "left"):
        js = [j for j in jobs if j[2] == sname]
        m = manos[sname]
        for c in range(0, len(js), a.batch):
            chunk = js[c:c + a.batch]
            t0 = time.time()
            R = fit_batch(m, [j[3] for j in chunk])
            dt = (time.time() - t0) / len(chunk)
            for (key, row, _, T, (Vh, Fh), (Vo, Fo)), r in zip(chunk, R):
                if a.fits_only:
                    trimesh.Trimesh(np.asarray(r["verts"], np.float64), m.faces, process=False).export(
                        sd / f"{key}__hand__{row}_mano.ply")
                    res.append({"key": key, "row": row, "side": sname, "seconds_fit": dt, "loss": float(r["loss"])})
                    continue
                hv, hf, ov, of_ = gt[key]
                gth = surface(hv, hf, 20000, 0)[0] * 1000
                gto = surface(ov, of_, 20000, 1)[0] * 1000
                fv = np.asarray(r["verts"], np.float64)
                jg, jp = m.joints_of(hv), np.asarray(r["joints"])
                out = {"key": key, "row": row, "side": sname, "seconds_fit": dt, "loss": float(r["loss"]),
                       "mpjpe": float(np.linalg.norm(jp - jg, axis=1).mean() * 1000),
                       "pa_mpjpe": pa_mpjpe(jp, jg) * 1000}
                fsamp = surface(fv, m.faces, 40000, 2)[0] * 1000
                out.update({f"hand/{k}": v for k, v in fs(fsamp, gth, TAUS_MM).items()})
                raws = surface(Vh, Fh, 40000, 2)[0] * 1000
                out.update({f"raw/{k}": v for k, v in fs(raws, gth, TAUS_MM).items()})
                ch, co = contact_mask(gth, gto), contact_mask(gto, gth)
                out.update(contact_scores(fsamp, gth, ch, prefix="contact_hand/"))
                out.update(contact_scores(raws, gth, ch, prefix="contact_raw/"))
                if len(Fo):
                    out.update(contact_scores(surface(Vo, Fo, 40000, 2)[0] * 1000, gto, co, prefix="contact_obj/"))
                d1 = cKDTree(T * 1000).query(fsamp)[0]
                d2 = cKDTree(fsamp).query(T * 1000)[0]
                p_, r_ = (d1 <= 2).mean(), (d2 <= 2).mean()
                out["fit_to_target_f@2"] = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
                if len(Fo):
                    V, Fs = np.r_[fv, Vo], np.r_[m.faces, Fo + len(fv)]
                    out.update({f"soup/{k}": v for k, v in
                                fs(surface(V, Fs, 40000, 2)[0] * 1000, np.r_[gth, gto], TAUS_MM).items()})
                    out["pen_pred_mm"], out["pen_pred_frac"] = penetration(fv, Vo, Fo)
                out["pen_gt_mm"], out["pen_gt_frac"] = penetration(fv, ov, of_)
                res.append(out)
                if sd:
                    trimesh.Trimesh(fv, m.faces, process=False).export(sd / f"{key}__hand__{row}_mano.ply")
                print(f"{key} {row}: hand F@2 raw {out['raw/f@2']:.2f} -> MANO {out['hand/f@2']:.2f}, MPJPE "
                      f"{out['mpjpe']:.1f}, pen {out.get('pen_pred_mm', np.nan):.1f} mm, {dt:.1f}s/fit", flush=True)
            pd.DataFrame(res).to_csv(a.out, index=False)
    df = pd.DataFrame(res)
    df.to_csv(a.out, index=False)
    print(df.groupby("row").mean(numeric_only=True).round(3).T.to_string(), flush=True)


if __name__ == "__main__":
    main()
