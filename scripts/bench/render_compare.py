"""Grasp and contact-map comparison figures on DexYCB lcd_v1 (CPU, numpy rasteriser).

Rows are frames, columns are methods. Every method is wrist-aligned to the ground truth (the benchmark's alignment).

  grasps    per method: camera view (top) and the same scene turned 90 degrees about the camera's vertical axis
            (bottom). Hand = MANO mesh, object = surface points.
  contact   per method: the hand on MANO's UV layout, each vertex coloured by its distance to that method's own
            object (dark red < 3 mm, black outline = contact, fading to grey at 15 mm), and below it the object
            seen from the camera, painted with its distance to the method's own hand.

    python scripts/bench/render_compare.py --gt gt.npz --frames frames.csv --img img/ --uv MANO_UV_right.obj \
        --row "GT=gt" --row "True depth=pts/true_depth" ... --out figs/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from skimage import measure

S = 240  # panel size
SKIN, OBJ = np.array([0.93, 0.76, 0.64]), np.array([0.55, 0.70, 0.86])
RED, GREY = np.array([0.62, 0.05, 0.05]), np.array([0.82, 0.82, 0.82])


def raster(V2, Z, F, C, H, W, img=None, zb=None, light=None):
    """Triangles V2[F] (pixels), depth Z, colours C (per vertex, (N,3)); flat Lambert from `light` normals if given."""
    img = np.ones((H, W, 3)) if img is None else img
    zb = np.full((H, W), np.inf) if zb is None else zb
    for fi, f in enumerate(F):
        p = V2[f]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        a, b, c = p
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        z = w0 * Z[f[0]] + w1 * Z[f[1]] + w2 * Z[f[2]]
        yy, xx = np.nonzero(m)
        yy, xx, z = yy + y0, xx + x0, z[m]
        ok = z < zb[yy, xx]
        yy, xx, z = yy[ok], xx[ok], z[ok]
        col = (w0[m][ok, None] * C[f[0]] + w1[m][ok, None] * C[f[1]] + w2[m][ok, None] * C[f[2]])
        if light is not None:
            col = col * light[fi]
        zb[yy, xx] = z
        img[yy, xx] = col
    return img, zb


def splat(P2, Z, C, img, zb, r=1.6):
    """Points as small discs, z-buffered."""
    H, W = zb.shape
    o = np.argsort(-Z)
    P2, Z, C = P2[o], Z[o], C[o]
    R = int(np.ceil(r))
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dx * dx + dy * dy > r * r:
                continue
            x = np.floor(P2[:, 0] + dx).astype(int)
            y = np.floor(P2[:, 1] + dy).astype(int)
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            x, y, z, c = x[ok], y[ok], Z[ok], C[ok]
            # keep nearest per pixel
            key = y * W + x
            best = np.full(H * W, np.inf)
            np.minimum.at(best, key, z)
            win = (z <= best[key]) & (z < zb[y, x])
            zb[y[win], x[win]] = z[win]
            img[y[win], x[win]] = c[win]
    return img, zb


def tri_light(V, F, R=np.eye(3)):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return (0.35 + 0.65 * np.abs((n @ R.T)[:, 2]))[:, None]  # two-sided, light from the (view) camera


def pt_normals(P, k=12):
    """Per-point local PCA normal (unsigned)."""
    t = cKDTree(P)
    _, nb = t.query(P, k)
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    return vt[:, -1]


def pt_shade(n, R=np.eye(3)):
    return (0.35 + 0.65 * np.abs((n @ R.T)[:, 2]))[:, None]


def dist_col(d):
    """mm -> colour: dark red < 3 mm, fading to grey at 15 mm."""
    t = np.clip((d - 3.0) / 12.0, 0, 1)[:, None]
    c = RED * (1 - t) + GREY * t
    c[d < 3.0] = RED
    return c


class Cam:
    """Perspective camera K with an optional rotation about the vertical axis through centre c; a square window."""

    def __init__(self, K, c, ang, window_pts):
        self.K, self.c = K, c
        a = np.deg2rad(ang)
        self.R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        uv, _ = self.proj_raw(window_pts)
        lo, hi = uv.min(0), uv.max(0)
        mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.25
        self.o, self.s = mid - half, S / (2 * half)

    def proj_raw(self, P):
        Q = (P - self.c) @ self.R.T + self.c
        q = Q @ self.K.T
        return q[:, :2] / q[:, 2:3], Q[:, 2]

    def __call__(self, P):
        uv, z = self.proj_raw(P)
        return (uv - self.o) * self.s, z


def load_uv(path):
    vt, fv, ft = [], [], []
    for ln in open(path):
        s = ln.split()
        if not s:
            continue
        if s[0] == "vt":
            vt.append([float(s[1]), float(s[2])])
        elif s[0] == "f":
            fv.append([int(p.split("/")[0]) - 1 for p in s[1:4]])
            ft.append([int(p.split("/")[1]) - 1 for p in s[1:4]])
    return np.array(vt), np.array(fv), np.array(ft)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames", required=True, help="csv with key, set, and one CD column per row label (optional)")
    ap.add_argument("--img", required=True)
    ap.add_argument("--uv", required=True)
    ap.add_argument("--row", action="append", required=True, help="LABEL=DIR (scorer npz) or LABEL=gt")
    ap.add_argument("--cd-col", action="append", default=[], help="LABEL=CSVCOL for the per-cell object CD label")
    ap.add_argument("--per-sheet", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.gt)
    keys = list(z["keys"])
    Rj, mf = z["J_regressor"], z["mano_f"]
    fr = pd.read_csv(a.frames)
    rows = [r.split("=", 1) for r in a.row]
    cdc = dict(c.split("=", 1) for c in a.cd_col)
    vt, fv, ft = load_uv(a.uv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
        fontb = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = fontb = ImageFont.load_default()

    def method(label, src, i, k):
        if src == "gt":
            P = z["obj_pose"][i]
            m = trimesh.Trimesh(z[f"ycb_{z['ycb'][i]}_v"] @ P[:, :3].T + P[:, 3], z[f"ycb_{z['ycb'][i]}_f"], process=False)
            return z["hand_v"][i], np.asarray(trimesh.sample.sample_surface(m, 20000, seed=0)[0])
        p = np.load(Path(src) / f"{k}.npz")
        H = p["hand_v"]
        if "obj_pts" in p:
            O = p["obj_pts"]
        else:
            O = np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(p["obj_v"], p["obj_f"], process=False), 20000, seed=0)[0])
        if len(O) > 20000:
            O = O[np.random.default_rng(0).choice(len(O), 20000, replace=False)]
        off = (Rj @ z["hand_v"][i])[0] - (Rj @ H)[0]  # wrist alignment
        return H + off, O + off

    for sname, grp in fr.groupby("set", sort=False):
        grp = grp.reset_index(drop=True)
        for sheet in range(0, len(grp), a.per_sheet):
            sub = grp.iloc[sheet:sheet + a.per_sheet]
            ncol = 1 + len(rows)
            G = Image.new("RGB", (ncol * S, 30 + len(sub) * 2 * S), "white")
            C = Image.new("RGB", (ncol * S, 30 + len(sub) * 2 * S), "white")
            dg, dc = ImageDraw.Draw(G), ImageDraw.Draw(C)
            for j, (lab, _) in enumerate([("Input", None)] + rows):
                for d in (dg, dc):
                    d.text((j * S + 8, 6), lab, fill="black", font=fontb)
            for r, f in enumerate(sub.itertuples()):
                i = keys.index(f.key)
                K = z["K"][i]
                Hg, Og = method("GT", "gt", i, f.key)
                allg = np.r_[Hg, Og]
                cen = allg.mean(0)
                cams = [Cam(K, cen, 0, allg), Cam(K, cen, 90, allg)]
                y0 = 30 + r * 2 * S
                # input image, cropped to the camera-view window
                im = Image.open(Path(a.img) / f"{f.key}.jpg").convert("RGB")
                c0 = cams[0]
                box = (c0.o[0], c0.o[1], c0.o[0] + S / c0.s, c0.o[1] + S / c0.s)
                crop = im.crop(tuple(int(round(b)) for b in box)).resize((S, S))
                for Img in (G, C):
                    Img.paste(crop, (0, y0))
                obj = f.grasp_obj.split("_", 1)[1].replace("_", " ") if hasattr(f, "grasp_obj") else ""
                info = f"{obj}\nocclusion {f.occ * 100:.0f}%" if hasattr(f, "occ") else obj
                for d in (dg, dc):
                    d.multiline_text((6, y0 + S + 8), info, fill="black", font=font)
                for j, (lab, src) in enumerate(rows, start=1):
                    try:
                        H, O = method(lab, src, i, f.key)
                    except FileNotFoundError:
                        continue
                    nO = pt_normals(O)
                    sh = pt_shade(nO)
                    dh = cKDTree(O).query(H)[0] * 1000
                    do = cKDTree(H).query(O)[0] * 1000
                    # grasps: two views
                    for v, cam in enumerate(cams):
                        img, zb = np.ones((S, S, 3)), np.full((S, S), np.inf)
                        h2, hz = cam(H)
                        img, zb = raster(h2, hz, mf, np.tile(SKIN, (len(H), 1)), S, S, img, zb, tri_light(H, mf, cam.R))
                        o2, oz = cam(O)
                        img, zb = splat(o2, oz, OBJ * pt_shade(nO, cam.R), img, zb)
                        G.paste(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)), (j * S, y0 + v * S))
                    # contact: UV hand + object painted from the camera
                    uvp = np.c_[vt[:, 0], 1 - vt[:, 1]] * (S - 16) + 8
                    cv = dist_col(dh)
                    cuv = np.zeros((len(vt), 3))
                    cuv[ft.ravel()] = cv[fv.ravel()]
                    uimg, _ = raster(uvp, np.zeros(len(vt)), ft, cuv, S, S)
                    cm = np.zeros((S, S))
                    mc = (dh < 3.0).astype(float)
                    mcu = np.zeros(len(vt))
                    mcu[ft.ravel()] = mc[fv.ravel()]
                    cm, _ = raster(uvp, np.zeros(len(vt)), ft, np.repeat(mcu[:, None], 3, 1), S, S, np.zeros((S, S, 3)))
                    U = Image.fromarray((np.clip(uimg, 0, 1) * 255).astype(np.uint8))
                    du = ImageDraw.Draw(U)
                    for cnt in measure.find_contours(cm[..., 0], 0.5):
                        du.line([(p[1], p[0]) for p in cnt], fill="black", width=2)
                    C.paste(U, (j * S, y0))
                    img, zb = np.ones((S, S, 3)), np.full((S, S), np.inf)
                    o2, oz = cams[0](O)
                    img, zb = splat(o2, oz, dist_col(do) * (0.55 + 0.45 * sh), img, zb)
                    C.paste(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)), (j * S, y0 + S))
                    # labels: object CD (from csv) and contact F1 at 3 mm against the GT map
                    txt = []
                    if lab in cdc and hasattr(f, cdc[lab]):
                        txt.append(f"obj CD {getattr(f, cdc[lab]):.1f}")
                    if src != "gt":
                        dgt = cKDTree(Og).query(z["hand_v"][i])[0] * 1000 < 3.0
                        pc = dh < 3.0
                        tp = (pc & dgt).sum()
                        f1 = 2 * tp / max(pc.sum() + dgt.sum(), 1)
                        txt.append(f"contact F1 {f1:.2f}")
                    for d, yy in ((dg, y0 + 2 * S - 22), (dc, y0 + 2 * S - 22)):
                        d.text((j * S + 6, yy), "  ".join(txt), fill="black", font=font)
                for d in (dg, dc):
                    d.line([(0, y0 + 2 * S - 1), (ncol * S, y0 + 2 * S - 1)], fill=(200, 200, 200), width=1)
            n = sheet // a.per_sheet
            G.save(out / f"grasps_{sname}_{n}.png")
            C.save(out / f"contact_{sname}_{n}.png")
            print("saved", sname, n, flush=True)


if __name__ == "__main__":
    main()
