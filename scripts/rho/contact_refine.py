"""Contact refinement of a learned depth ratio: search a narrow window around the head's rho for the first touch.

The meshes are an eval_pair --obj-depth learned run's (object placed at rho_used = the head's rho). A wrong rho scales
the object about the camera centre, so the object at ratio rho is its mesh times rho / rho_used. For each frame this
sweeps rho over prior * [1 - window, 1 + window] (volumetric overlap and contact, as scripts/m3/contact_depth.py) and
saves the whole sweep, so pick rules can be compared offline. Pick rule here: the contact solutions are the touching
rhos (overlap fraction <= max_frac, contact > 0) next to an overlapping run (overlap > max_frac); take the one nearest
the prior; with no overlap in the window keep the prior if it touches, else the touching rho nearest it; with no
touch at all keep the prior.

    python contact_refine.py --rows rows.parquet --meshes s3://.../meshes --out DIR [--window 0.08] [--workers 4]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "m3"))
from contact_depth import samples, sweep_vox  # noqa: E402


def pick(sw, prior, max_frac):
    rho, f, ct = sw.rho.values, sw.overlap_frac.values, sw.contact_vox.values
    touch = (f <= max_frac) & (ct > 0)
    over = f > max_frac
    sols = []
    if over.any():
        for k in range(len(rho)):
            if touch[k] and ((k > 0 and over[k - 1]) or (k + 1 < len(rho) and over[k + 1])):
                sols.append(float(rho[k]))
        # a touching run may sit a step away from the overlap when the step skips the boundary: nearest touch per side
        if not sols:
            for k0 in np.flatnonzero(over):
                for rng in (range(k0, -1, -1), range(k0, len(rho))):
                    for k in rng:
                        if touch[k]:
                            sols.append(float(rho[k]))
                            break
    if sols:
        return min(sols, key=lambda s: abs(s - prior)), sols
    if touch.any():
        return float(rho[touch][np.argmin(np.abs(rho[touch] - prior))]), []
    return float(prior), []


def one(job):
    key, fh, fo, rho_used, prior, rho_gt, a = job
    import trimesh
    with tempfile.TemporaryDirectory() as td:
        if fh.startswith("s3://"):
            lh, lo = os.path.join(td, "h.ply"), os.path.join(td, "o.ply")
            for s, d in ((fh, lh), (fo, lo)):
                subprocess.run(["aws", "s3", "cp", "--quiet", s, d], check=True)
            fh, fo = lh, lo
        mh, mo = trimesh.load(fh, process=False), trimesh.load(fo, process=False)
        hp, _ = samples(np.asarray(mh.vertices), np.asarray(mh.faces), 20 * a.n, 0)
        op, _ = samples(np.asarray(mo.vertices) / rho_used, np.asarray(mo.faces), 20 * a.n, 1)
    grid = prior * np.arange(1 - a.window, 1 + a.window + 1e-9, a.step)
    sw = sweep_vox(hp, op, grid, a.vox)
    sw.insert(0, "key", key)
    r, sols = pick(sw, prior, a.max_frac)
    return {"key": key, "rho_gt": rho_gt, "prior": prior, "rho_contact": r, "n_sol": len(sols),
            "sols": str(np.round(sols, 4).tolist()), "max_overlap_frac": float(sw.overlap_frac.max())}, sw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="rows.parquet of the --obj-depth learned run")
    ap.add_argument("--meshes", required=True, help="meshes dir or s3:// prefix of that run")
    ap.add_argument("--prior-col", default="rho_learned")
    ap.add_argument("--window", type=float, default=0.08)
    ap.add_argument("--step", type=float, default=0.0025)
    ap.add_argument("--vox", type=float, default=0.002)
    ap.add_argument("--max-frac", type=float, default=0.03)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = pd.read_parquet(a.rows)
    rr = R[R.part == "rho"].groupby("key").first()
    if a.meshes.startswith("s3://"):
        ls = subprocess.run(["aws", "s3", "ls", a.meshes.rstrip("/") + "/"], capture_output=True, text=True).stdout
        names = {ln.split()[-1] for ln in ls.splitlines() if ln.endswith(".ply")}
        base = a.meshes.rstrip("/") + "/"
    else:
        names = {p.name for p in Path(a.meshes).glob("*.ply")}
        base = a.meshes.rstrip("/") + "/"
    done = set()
    if (out / "picks.parquet").exists():
        done = set(pd.read_parquet(out / "picks.parquet").key)
    jobs = []
    for k, r in rr.iterrows():
        fh = [n for n in names if n.startswith(f"{k}__hand__")]
        fo = [n for n in names if n.startswith(f"{k}__obj__")]
        if fh and fo and k not in done and np.isfinite(r[a.prior_col]):
            jobs.append((k, base + fh[0], base + fo[0], float(r.rho_used), float(r[a.prior_col]), float(r.rho_gt), a))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} frames to do ({len(done)} done)", flush=True)
    picks, sweeps = [], []
    with Pool(a.workers) as pool:
        for n, (p, sw) in enumerate(pool.imap_unordered(one, jobs)):
            picks.append(p)
            sweeps.append(sw)
            if n % 10 == 0 or n == len(jobs) - 1:
                print(f"{n + 1}/{len(jobs)} {p['key']}: gt {p['rho_gt']:.4f} prior {p['prior']:.4f} "
                      f"contact {p['rho_contact']:.4f} sols {p['sols']}", flush=True)
                P = pd.DataFrame(picks)
                if (out / "picks.parquet").exists():
                    P = pd.concat([pd.read_parquet(out / "picks.parquet"), P]).drop_duplicates("key", keep="last")
                    S = pd.concat([pd.read_parquet(out / "sweeps.parquet"), *sweeps])
                else:
                    S = pd.concat(sweeps)
                P.to_parquet(out / "picks.parquet")
                S.to_parquet(out / "sweeps.parquet")
                picks, sweeps = [], []
    P = pd.read_parquet(out / "picks.parquet")
    for c in ("prior", "rho_contact"):
        e = (P[c] / P.rho_gt - 1).abs() * 100
        print(f"{c:12s} |err|% median {e.median():.2f}  p90 {e.quantile(.9):.2f}  <0.5% {(e < .5).mean():.2f}  "
              f"n {len(e)}")


if __name__ == "__main__":
    main()
