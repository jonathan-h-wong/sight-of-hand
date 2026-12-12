"""Real hand textures for the M2 Cycles renders: MANO's own hand scans (handsOnly_SCANS: 3dMD scans with per-vertex
colour, about 1 mm vertex spacing) baked into MANO's UV layout (MANO_UV_{right,left}.obj) through the MANO
registrations of the same scans (handsOnly_REGISTRATIONS_r_l, 778 vertices, sub-mm aligned to the scan).

Per texel of the UV layout: the point P and normal N on the registered MANO surface; a ray along -N from P + 6 mm N
(and along +N from P - 6 mm N) to the scan; the hit nearest P gives
  albedo   the scan's vertex colours interpolated at the hit (sRGB as captured; the scanner's flash lighting is soft)
  height   the scan's own fine relief at the hit: each scan vertex's offset from a Taubin-smoothed copy of the scan
           (a few mm), along the smoothed normal -> creases, knuckle folds, nail edges as a bump map. Measured on the
           scan, not against the registration, whose 5 mm flat triangles would print their facets into the map
Texels without a hit within 6 mm are inpainted; islands are dilated so mip-mapping does not bleed the background.

Left-hand scans are baked into MANO_UV_left.obj's layout: MANO left and right share the topology vertex for vertex
(mirrored), so a right hand rendered with the left UVs wears the mirrored left-hand skin. Licence: MANO
(non-commercial research; no redistribution), as the MANO model itself.

Writes <out>/<name>_albedo.png (sRGB 8 bit), <name>_height.png (16 bit, 0.5 = 0, +-HMAX metres full range),
index.json (name, side, uv layout, hole fraction, height scale).

    python bake_hand_textures.py --scans handsOnly_SCANS.zip --regs handsOnly_REGISTRATIONS_r_l.zip \\
        --uv-dir mano/ --out hand_tex/ --per-subject 4
"""
import argparse
import io
import json
import re
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HMAX = 0.0015  # height map full range (+-1.5 mm)
_G = {}


def read_uv_obj(p):
    vt, f, ft = [], [], []
    for line in open(p):
        s = line.split()
        if not s:
            continue
        if s[0] == "vt":
            vt.append([float(x) for x in s[1:3]])
        elif s[0] == "f":
            a = [x.split("/") for x in s[1:4]]
            f.append([int(x[0]) - 1 for x in a])
            ft.append([int(x[1]) - 1 for x in a])
    return np.array(vt), np.array(f), np.array(ft)


def taubin(V, F, iters, lamb=0.5, mu=-0.53):
    """Taubin smoothing with a uniform umbrella operator; vertices without faces stay put."""
    import scipy.sparse as sp
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(V), len(V))).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    W = sp.diags(1.0 / np.maximum(deg, 1)) @ A
    iso = deg == 0
    X = V.copy()
    for _ in range(iters):
        for f in (lamb, mu):
            D = W @ X - X
            D[iso] = 0
            X = X + f * D
    return X


def raster_uv(vt, ft, size):
    """Texel centres covered by each UV triangle -> (face index, barycentrics, pixel ij)."""
    P = np.stack([vt[:, 0] * size - 0.5, (1 - vt[:, 1]) * size - 0.5], -1)
    fs, bs, ij = [], [], []
    for fi, t in enumerate(ft):
        a, b, c = P[t]
        lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        hi = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        xs, ys = np.meshgrid(np.arange(max(lo[0], 0), min(hi[0], size - 1) + 1),
                             np.arange(max(lo[1], 0), min(hi[1], size - 1) + 1))
        q = np.stack([xs.ravel(), ys.ravel()], -1).astype(np.float64)
        T = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
        if abs(np.linalg.det(T)) < 1e-9:
            continue
        l12 = np.linalg.solve(T, (q - a).T).T
        w = np.c_[1 - l12.sum(1), l12]
        m = (w >= -1e-6).all(1)
        fs.append(np.full(m.sum(), fi))
        bs.append(w[m])
        ij.append(q[m].astype(int))
    return np.concatenate(fs), np.concatenate(bs), np.concatenate(ij)


def _init(scans, regs, uv_dir, size, smooth_it=30):
    _G.update(scans=zipfile.ZipFile(scans), regs=zipfile.ZipFile(regs), size=size, smooth_it=smooth_it)
    for side in ("right", "left"):
        vt, f, ft = read_uv_obj(Path(uv_dir) / f"MANO_UV_{side}.obj")
        _G[side] = (f, raster_uv(vt, ft, size))


def bake(name):
    import cv2
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    side = "right" if name.endswith("r") else "left"
    size = _G["size"]
    f, (fi, bary, ij) = _G[side]
    scan = trimesh.load(io.BytesIO(_G["scans"].read(f"handsOnly_SCANS/{name}.ply")), file_type="ply", process=False)
    reg = trimesh.load(io.BytesIO(_G["regs"].read(f"handsOnly_REGISTRATIONS_r_l/{name}.ply")), file_type="ply",
                       process=False)
    rv = np.asarray(reg.vertices, np.float64)
    rn = trimesh.Trimesh(rv, f, process=False).vertex_normals
    P = np.einsum("nk,nkc->nc", bary, rv[f[fi]])
    N = np.einsum("nk,nkc->nc", bary, rn[f[fi]])
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    ix = RayMeshIntersector(scan)
    best_d = np.full(len(P), np.inf)
    hit_tri = np.full(len(P), -1)
    hit_loc = np.zeros_like(P)
    for sgn in (1.0, -1.0):
        o = P + sgn * 0.006 * N
        tri, ray, loc = ix.intersects_id(o, -sgn * N, multiple_hits=True, return_locations=True)
        d = np.abs(np.einsum("nc,nc->n", loc - P[ray], N[ray]))
        ok = d < 0.006
        for t_, r_, l_, d_ in zip(tri[ok], ray[ok], loc[ok], d[ok]):
            if d_ < best_d[r_]:
                best_d[r_], hit_tri[r_], hit_loc[r_] = d_, t_, l_
    good = hit_tri >= 0
    fn = np.asarray(scan.face_normals)
    good[good] &= np.abs(np.einsum("nc,nc->n", fn[hit_tri[good]], N[good])) > 0.5  # not a neighbouring finger's side
    col = np.asarray(scan.visual.vertex_colors, np.float64)[:, :3]
    sv = np.asarray(scan.vertices, np.float64)
    smv = taubin(sv, np.asarray(scan.faces), _G.get("smooth_it", 30))
    smn = trimesh.Trimesh(smv, scan.faces, process=False).vertex_normals
    relief = np.einsum("nc,nc->n", sv - smv, smn)
    relief = np.where(np.abs(relief) > 0.001, 0.0, np.clip(relief, -0.0006, 0.0006))  # open scan edges shrink: drop
    sf = np.asarray(scan.faces)
    from trimesh.triangles import points_to_barycentric
    b2 = points_to_barycentric(np.asarray(scan.vertices)[sf[hit_tri[good]]], hit_loc[good])
    c = np.einsum("nk,nkc->nc", np.clip(b2, 0, 1), col[sf[hit_tri[good]]])
    h = np.einsum("nk,nk->n", np.clip(b2, 0, 1), relief[sf[hit_tri[good]]])
    alb = np.zeros((size, size, 3), np.float32)
    hgt = np.zeros((size, size), np.float32)
    cover = np.zeros((size, size), np.uint8)   # inside a UV island
    valid = np.zeros((size, size), np.uint8)   # baked from the scan
    cover[ij[:, 1], ij[:, 0]] = 1
    gi = ij[good]
    alb[gi[:, 1], gi[:, 0]] = c
    hgt[gi[:, 1], gi[:, 0]] = h
    valid[gi[:, 1], gi[:, 0]] = 1
    # scanner artefacts (green / blue markers, background at the rim): skin always has red >= green >= blue-ish
    bad = (alb[..., 1] > alb[..., 0] * 1.02) | (alb[..., 2] > alb[..., 0] * 1.1)
    valid[bad] = 0
    hole = float(1 - valid.sum() / max(cover.sum(), 1))
    # inpaint holes inside islands, then dilate everything outside the islands (no background bleed in mips)
    miss = ((valid == 0) * 255).astype(np.uint8)
    alb8 = cv2.inpaint(np.clip(alb, 0, 255).astype(np.uint8), miss, 5, cv2.INPAINT_TELEA)
    hgt = np.where(valid > 0, hgt, 0.0)  # holes: no relief (an inpainted height ramp reads as a bump)
    m = (valid > 0).astype(np.float32)
    k = 5.0  # texels (about 1.5 mm): drop the scanner's broad low-frequency wobble, keep creases and folds
    lp = cv2.GaussianBlur(hgt * m, (0, 0), k) / np.maximum(cv2.GaussianBlur(m, (0, 0), k), 1e-3)
    det = np.where(m > 0, hgt - lp, 0.0)
    out16 = np.clip(det / HMAX * 32767 + 32768, 0, 65535).astype(np.uint16)
    return name, side, alb8, out16, hole, float(np.std(det[m > 0]) * 1000)


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans", required=True)
    ap.add_argument("--regs", required=True)
    ap.add_argument("--uv-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--per-subject", type=int, default=4, help="scans per subject (half right, half left)")
    ap.add_argument("--max-hole", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smooth-it", type=int, default=30, help="Taubin iterations for the relief reference surface")
    ap.add_argument("--only", help="comma list of scan names (debug)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(n.split("/")[-1][:-4] for n in zipfile.ZipFile(a.scans).namelist() if n.endswith(".ply"))
    if a.only:
        pick = a.only.split(",")
    else:
        rng = np.random.default_rng(0)
        by = {}
        for n in names:
            s, side = re.match(r"(\d+)_\d+([lr])", n).groups()
            by.setdefault((s, side), []).append(n)
        pick = []
        for (s, side), ns in sorted(by.items()):
            pick += list(rng.choice(ns, min(len(ns), max(a.per_subject // 2, 1)), replace=False))
    print(f"{len(names)} scans, baking {len(pick)}", flush=True)
    idx = []
    with Pool(a.workers, initializer=_init, initargs=(a.scans, a.regs, a.uv_dir, a.size, a.smooth_it)) as pool:
        for name, side, alb, hgt, hole, hstd in pool.imap_unordered(bake, pick):
            ok = hole <= a.max_hole
            print(f"{name} {side} hole {hole:.3f} crease std {hstd:.3f} mm {'ok' if ok else 'SKIP'}", flush=True)
            if not ok:
                continue
            cv2.imwrite(str(out / f"{name}_albedo.png"), alb[..., ::-1])
            cv2.imwrite(str(out / f"{name}_height.png"), hgt)
            idx.append({"name": name, "side": side, "uv": f"MANO_UV_{side}.obj", "hole": hole, "hmax_m": HMAX,
                        "crease_std_mm": hstd, "subject": name.split("_")[0]})
    (out / "index.json").write_text(json.dumps(sorted(idx, key=lambda r: r["name"]), indent=1))
    print(f"wrote {len(idx)} textures to {out}")


if __name__ == "__main__":
    main()
