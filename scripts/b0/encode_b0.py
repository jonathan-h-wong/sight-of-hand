"""Encode B0 samples into Pixal3D's view-aligned toolkit layout, plus the P1 round trip and P2 alignment checks
(docs/baseline_b0_training_spec.md, sections 2.5-2.7 and 3). GPU; run from a Pixal3D checkout (PYTHONPATH has
Pixal3D, this repo and sight-of-hand-eval).

Per kept sample (filters below), with D_n = 1 and mesh_scale = total_scale = 1 / L_n:
  renders_cond/<key>/view00.png       RGBA, the frame padded to the square centred on the principal point (S x S,
                                      native pixels; the dataset resizes), alpha = modal hand + grasped object
  renders_cond/<key>/transforms.json  camera_angle_x, one frame with the canonical front camera at distance 1
  shape_latents/shape_enc_next_dc_f16c32_fp16_{512,1024}_view/<key>/view00.npz (+ view00_scale.json)
  ss_latents/ss_enc_conv3d_16l8_fp16_64_view/<key>/view00.npz (+ view00_scale.json)   from the 1024 latent coords
  <sub-root>/metadata.csv             the columns the stock datasets filter on
The soup (MANO hand + grasped YCB object, concatenated, no union) goes straight to the grid frame with
sight_of_hand.b0.geometry.cam_to_grid: no sphere normalization, no per-mesh box scale, no transform_mesh.

Filters (spec 2.2-2.4; the penetration and approach selection was done by build_b0_dataset.py):
  contained (soup inside the cube, 2/1024 margin) | hand and object amodal >= --min-inside inside the frame |
  d within [--d-min, --d-max] (defaults: the 0.5 / 99.5 percentiles of train) | some modal pixel of the hand or object.

    python encode_b0.py --split train --out /workspace/b0 [--limit N] [--roundtrip 64 --overlays 16]

C1 crops (--crop hand|obj; sight_of_hand.b0.crop): one part only (MANO hand, or the grasped object) in its own padded
bounding cube, the virtual camera rotated to the part centre and the frame resampled into it (--crop-px square,
alpha = the same modal hand + object mask). The same frame filters as B0, so the keys match. Adds crop_geo.parquet
(per key: R, centre distance r, L_n, camera_angle_x, cube side in mm) and the crop record in view00_scale.json.
"""
import argparse
import io
import json
import os
import sys

# one BLAS/OpenMP thread per process: with ~250 pool workers each starting a thread per core, thread creation fails
# (OpenBLAS blas_thread_init) and workers die or hang. Set before numpy is imported; spawned children inherit it.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0 import geometry as G  # noqa: E402

BUCKET = "xray-hands"
SHAPE_ENC = "microsoft/TRELLIS.2-4B/ckpts/shape_enc_next_dc_f16c32_fp16"
SHAPE_DEC = "microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16"
SS_ENC = "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
SS_DEC = "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
SHAPE_NAME = "shape_enc_next_dc_f16c32_fp16_{res}_view"
SS_NAME = "ss_enc_conv3d_16l8_fp16_64_view"
TAUS_MM = (1.0, 2.0, 5.0)


def s3_client():
    import boto3
    from botocore.config import Config
    return boto3.client("s3", config=Config(retries={"max_attempts": 10, "mode": "adaptive"},
                                            read_timeout=300, connect_timeout=60))


def s3_get(s3, key, tries=8):
    """Whole-object read with retries: one dropped read must not kill a multi-hour encode."""
    for t in range(tries):
        try:
            return s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except Exception as e:
            if t == tries - 1:
                raise
            print(f"[retry {t + 1}] {key}: {e}", flush=True)
            time.sleep(min(60, 5 * 2 ** t))


def apply_filters(idx, split, a):
    tr = idx[idx.split == "train"]
    d_min = a.d_min if a.d_min is not None else float(np.percentile(tr.d, 0.5))
    d_max = a.d_max if a.d_max is not None else float(np.percentile(tr.d, 99.5))
    x = idx[idx.split == split].copy()
    steps = {"total": len(x)}
    flt = [("contained", x.contained),
           ("hand_inside", x.hand_inside_frac >= a.min_inside),
           ("obj_inside", x.obj_inside_frac >= a.min_inside),
           ("depth_range", (x.d >= d_min) & (x.d <= d_max)),
           ("modal_visible", (x.hand_modal_px + x.obj_modal_px) > 0)]
    if getattr(a, "crop_filters_only", False):  # per-part crops: the B0 full-frame cube and wrist-depth range do not apply
        flt = [f for f in flt if f[0] not in ("contained", "depth_range")]
    for name, m in flt:
        x = x[m.loc[x.index]]
        steps[name] = len(x)
    return x, {"d_min": d_min, "d_max": d_max, "steps": steps}


class Meshes:
    def __init__(self, data):
        from hoiaudit.sources import common
        from sight_of_hand.amodal.dexycb import YCB
        common.MANO_DIR = Path(data) / "mano" / "mano_v1_2" / "models"
        self.faces = {s: np.asarray(common.mano(s, False).faces, np.int64) for s in ("left", "right")}
        self.ycb, self.YCB, self.root = {}, YCB, Path(data) / "dexycb" / "models"

    def obj(self, yid):
        if yid not in self.ycb:
            import trimesh
            m = trimesh.load(self.root / self.YCB[yid] / "textured_simple.obj", process=False, force="mesh")
            self.ycb[yid] = (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64))
        return self.ycb[yid]

    def soup(self, z):
        hv = z["hand_v"].astype(np.float64)
        if "obj_v" in z:  # a mesh shipped with the sample (M2: GraspXL / Objaverse objects), object frame
            V0, F0 = z["obj_v"].astype(np.float64), z["obj_f"].astype(np.int64)
        else:
            V0, F0 = self.obj(int(z["ycb"]))
        P = z["obj_pose"].astype(np.float64)
        ov = V0 @ P[:, :3].T + P[:, 3]
        fh = self.faces[str(z["side"])]
        V = np.concatenate([hv, ov])
        F = np.concatenate([fh, F0 + len(hv)])
        part = np.r_[np.zeros(len(hv), np.int8), np.ones(len(ov), np.int8)]
        return V, F, part, (hv, fh), (ov, F0)


def dual_grid(o_voxel, torch, g, F, res):
    v = torch.from_numpy(g).float().contiguous()
    f = torch.from_numpy(F).long().contiguous()
    idx, dv, inter = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=v, faces=f, grid_size=res, aabb=[[-0.5] * 3, [0.5] * 3],
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False)
    dv = (dv.float() * res - idx.float())
    assert torch.all(dv >= -1e-3) and torch.all(dv <= 1 + 1e-3)
    dv = (dv.clamp(0, 1) * 255).to(torch.uint8)
    inter = (inter[:, 0:1] + 2 * inter[:, 1:2] + 4 * inter[:, 2:3]).to(torch.uint8)
    return idx, dv, inter


def to_sparse(sp, torch, idx, dv, inter):
    coords = torch.cat([torch.zeros_like(idx[:, :1]), idx], -1).int()
    vertices = sp.SparseTensor((dv.float() / 255.0), coords)
    inter = inter.long()
    intersected = vertices.replace(torch.cat([inter % 2, inter // 2 % 2, inter // 4 % 2], -1).bool())
    return vertices.cuda(), intersected.cuda()


def rgba(jpg, lab, row):
    img = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
    lm = np.asarray(Image.open(io.BytesIO(lab)))
    a = ((lm > 0) * 255).astype(np.uint8)
    im = np.concatenate([img, a[..., None]], -1)
    return G.pad_image(im, int(row.S), int(row.pad_x), int(row.pad_y))


def surface(V, F, n, seed=0):
    import trimesh
    pts, fi = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), n, seed=seed)
    return pts, fi


def fscores(pred, gt, taus=TAUS_MM):
    from scipy.spatial import cKDTree
    d_pg = cKDTree(gt).query(pred)[0]
    d_gp = cKDTree(pred).query(gt)[0]
    out = {"chamfer_mm": float((d_pg.mean() + d_gp.mean()) / 2)}
    for t in taus:
        p, r = (d_pg <= t).mean(), (d_gp <= t).mean()
        out[f"f@{t:g}mm"] = float(2 * p * r / (p + r)) if p + r > 0 else 0.0
    return out


def splat(uv, S, r=1):
    m = np.zeros((S, S), bool)
    u = np.round(uv).astype(int)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            x, y = u[:, 0] + dx, u[:, 1] + dy
            ok = (x >= 0) & (x < S) & (y >= 0) & (y < S)
            m[y[ok], x[ok]] = True
    return m


_W = {}


def _winit(data, res_list, rc, crop=None, ss_dg=False, geo_table=None):
    import torch
    torch.set_num_threads(1)
    _W.update(meshes=Meshes(data), res=res_list, rc=Path(rc), crop=crop, ss_dg=ss_dg, geo_table=geo_table)


def full_rgba(jpg, lab):
    img = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
    a = ((np.asarray(Image.open(io.BytesIO(lab))) > 0) * 255).astype(np.uint8)
    return np.concatenate([img, a[..., None]], -1)


def prep(job):
    """CPU side of one sample (pool worker): soup -> grid -> dual grids; RGBA image + transforms.json on disk."""
    import torch
    import o_voxel
    key, f, row, chk = job
    t_start = time.time()
    try:
        z = np.load(io.BytesIO(f["npz"]))
        V, F, part, hand, obj = _W["meshes"].soup(z)
        rc = _W["rc"] / key
        rc.mkdir(parents=True, exist_ok=True)
        cr = _W["crop"]
        if cr:  # one part in its own cube; the image resampled into the part's virtual camera
            V, F = hand if cr["part"] == "hand" else obj
            if _W.get("geo_table"):  # --crop-geo: a precomputed (box-driven) crop, sight_of_hand.joint.boxcrop
                if key not in _W["geo_table"]:
                    return key, None, "no crop geometry"
                rec = _W["geo_table"][key]
                if "box" in rec:  # --crop-boxes: a 2D box -> box crop at the oracle depth (joint.boxcrop, as prep_joint)
                    from sight_of_hand.joint import boxcrop as BC
                    geo = BC.box_crop(rec["box"], z["K"].astype(np.float64), BC.part_distance(V), cr["pad"], cr["px"])
                else:
                    geo = C.from_record(rec)
            else:
                geo = C.part_crop(V, cr["pad"], cr["px"])
            d, L, cax = geo["r"], geo["L_n"], geo["camera_angle_x"]
            g = C.cam_to_grid(V, geo)
            im = C.crop_image(full_rgba(f["jpg"], f["png"]), z["K"].astype(np.float64), geo)
        else:
            d, L, cax = float(row["d"]), float(row["L_n"]), float(row["camera_angle_x"])
            geo = {"R": np.eye(3), "r": d, "L_n": L}
            g = G.cam_to_grid(V, d, L)
            im = rgba(f["jpg"], f["png"], pd.Series(row))
        if not G.contained(g, 1.0 / 1024):
            return key, None, f"outside cube {np.abs(g).max():.4f}"
        Image.fromarray(im, "RGBA").save(rc / "view00.png")
        (rc / "transforms.json").write_text(json.dumps({
            "camera_angle_x": cax, "mesh_scale": 1.0 / L,
            "frames": [{"file_path": "view00.png", "camera_angle_x": cax,
                        "transform_matrix": G.front_transform_matrix(G.D_N)}]}))
        tm, grids = {"prep": time.time() - t_start}, {}
        for r in _W["res"]:
            t1 = time.time()
            grids[r] = tuple(t.numpy() for t in dual_grid(o_voxel, torch, g, F, r))
            tm[f"dg{r}"] = time.time() - t1
        tm["n_faces"] = int(len(F))
        c64 = None
        if _W["ss_dg"]:  # stage 1 target straight from the 1024 dual grid: its cells at 64^3 (no 1024 encode)
            t1 = time.time()
            dg = dual_grid(o_voxel, torch, g, F, 1024)
            c64 = np.unique(dg[0].numpy() // 16, axis=0).astype(np.uint8)
            tm["dg1024_cells"] = time.time() - t1
            if chk:  # keep the full grid: the parent checks these cells against the 1024 encoder's coordinates
                grids["chk1024"] = tuple(t.numpy() for t in dg)
        return key, {"grids": grids, "V": V, "g": g, "hand": hand, "obj": obj, "K": z["K"], "tm": tm,
                     "geo": geo, "dLc": (d, L, cax), "c64": c64}, None
    except Exception as e:  # recorded, not fatal
        return key, None, repr(e)[:300]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--data", default="/workspace/data", help="mano/ and dexycb/models")
    ap.add_argument("--out", default="/workspace/b0")
    ap.add_argument("--res", default="512,1024")
    ap.add_argument("--min-inside", type=float, default=0.5)
    ap.add_argument("--d-min", type=float)
    ap.add_argument("--d-max", type=float)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--roundtrip", type=int, default=0, help="P1: decode this many samples, score vs GT soup")
    ap.add_argument("--overlays", type=int, default=0, help="P2: write this many alignment overlays")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--crop", choices=["none", "hand", "obj"], default="none", help="C1: one part in its own cube")
    ap.add_argument("--crop-pad", type=float, default=1.1)
    ap.add_argument("--crop-px", type=int, default=512)
    ap.add_argument("--ss-from-dg", action="store_true",
                    help="stage 1 target = the 1024 dual grid's 64^3 cells, without encoding 1024 latents (checked "
                         "against the encoder on the first 20 samples)")
    ap.add_argument("--shard", default="0/1", help="i/n: encode every n-th kept sample starting at i")
    ap.add_argument("--crop-boxes", help="parquet (key, box = x0 y0 x1 y1 frame px): crop each key's part from this 2D box "
                    "(sight_of_hand.joint.boxcrop.box_crop, pad --crop-pad, oracle depth); keys without one are skipped")
    ap.add_argument("--crop-filters-only", action="store_true",
                    help="skip B0's full-frame cube and wrist-depth filters (crop encodes of new datasets, e.g. M2)")
    ap.add_argument("--crop-geo", help="parquet of per-key crop records (crop.to_record columns + key): use these crops "
                    "instead of the GT-vertex cube (joint flow: box-driven crops); keys without one are skipped")
    a = ap.parse_args()
    crop = None if a.crop == "none" else {"part": a.crop, "pad": a.crop_pad, "px": a.crop_px}

    import boto3
    import torch
    import o_voxel
    import pixal3d.models as models
    import pixal3d.modules.sparse as sp
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import project_points_to_image_batch
    torch.set_grad_enabled(False)
    s3 = s3_client()
    res_list = [int(r) for r in a.res.split(",")]
    out = Path(a.out) / a.split
    rc = out / "renders_cond"
    rc.mkdir(parents=True, exist_ok=True)

    idx = pd.read_parquet(io.BytesIO(s3_get(s3, f"{a.prefix}/index.parquet")))
    keep, fstats = apply_filters(idx, a.split, a)
    if a.limit:
        keep = keep.sample(min(a.limit, len(keep)), random_state=0) if a.split != "train" else keep.head(a.limit)
    si, sn = map(int, a.shard.split("/"))
    geo_table = None
    if a.crop_geo:
        gt_ = pd.read_parquet(a.crop_geo)
        geo_table = {r["key"]: r for r in gt_.to_dict("records")}
        keep = keep[keep.key.isin(geo_table)]
        fstats["crop_geo"] = {"path": a.crop_geo, "keys": len(geo_table), "kept_with_geo": int(len(keep))}
    if a.crop_boxes:
        bt = pd.read_parquet(a.crop_boxes)
        geo_table = {r["key"]: {"box": [float(x) for x in r["box"]]} for r in bt.to_dict("records")}
        keep = keep[keep.key.isin(geo_table)]
        fstats["crop_boxes"] = {"path": a.crop_boxes, "keys": len(geo_table), "kept": int(len(keep))}
    keep = keep.iloc[si::sn]
    print(json.dumps(fstats), f"shard {a.shard}: {len(keep)}", flush=True)
    rows = keep.set_index("key")
    from multiprocessing import get_context
    # spawn, not fork: the parent has already imported torch / the CUDA extensions, and forked children can deadlock
    pool = get_context("spawn").Pool(a.workers, initializer=_winit, initargs=(a.data, res_list, str(rc), crop, a.ss_from_dg, geo_table))
    enc = models.from_pretrained(SHAPE_ENC).eval().cuda()
    ss_enc = models.from_pretrained(SS_ENC).eval().cuda()
    dec = models.from_pretrained(SHAPE_DEC).eval().cuda() if a.roundtrip else None
    rt_keys = set(keep.key.sample(min(a.roundtrip, len(keep)), random_state=1)) if a.roundtrip else set()
    ov_keys = set(list(rt_keys)[:a.overlays])
    crop_recs, chk_rows = [], []
    rt_rows, recs, t0, n, errs = [], {"rc": [], "ss": [], **{r: [] for r in res_list}}, time.time(), 0, []
    (out / "p2").mkdir(exist_ok=True)
    saver = ThreadPoolExecutor(8)

    def save_npz(path, **kw):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **kw)

    def save_json(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    cnt = [0]

    def jobs():
        for sh in sorted(rows.shard.unique()):
            body = io.BytesIO(s3_get(s3, f"{a.prefix}/shards/{sh}"))
            mem = {}
            with tarfile.open(fileobj=body) as tf:
                for m in tf:
                    k, ext = m.name.rsplit(".", 1)
                    if k in rows.index:
                        mem.setdefault(k, {})[ext] = tf.extractfile(m).read()
            print(f"shard {sh}: {len(mem)} samples queued, {time.time() - t0:.0f}s", flush=True)
            for key, f in mem.items():
                cnt[0] += 1
                yield key, f, rows.loc[key].to_dict(), cnt[0] <= 20

    for key, P, err in pool.imap_unordered(prep, jobs(), chunksize=4):
        if P is None:
            errs.append((key, err))
            print(f"[skip] {key}: {err}", flush=True)
            continue
        row = rows.loc[key]
        (d, L, cax), geo = P["dLc"], P["geo"]
        g = P["g"]
        t_gpu = time.time()
        scale = {"total_scale": 1.0 / L, "L_n": L, "d": d, "D_n": G.D_N, "camera_angle_x": cax}
        if crop:
            scale.update(C.to_record(geo), crop_part=crop["part"], wrist_d=float(row.d))
            crop_recs.append({"key": key, **C.to_record(geo)})
        lat = {}
        for r in res_list:
            vi, dv, it = (torch.from_numpy(x) for x in P["grids"][r])
            if len(vi) == 0:  # degenerate part (no dual-grid cell at this res): the sparse VAE cannot take it
                errs.append((key, f"empty dual grid at {r}"))
                lat = None
                break
            vert, inter = to_sparse(sp, torch, vi, dv, it)
            zz = enc(vert, inter)
            if not torch.isfinite(zz.feats).all():
                errs.append((key, f"non-finite latent at {r}"))
                lat = None
                break
            lat[r] = (zz, len(vi))
        if lat is None:
            continue
        for r, (zz, nv) in lat.items():
            pack = {"feats": zz.feats.float().cpu().numpy(), "coords": zz.coords[:, 1:].cpu().numpy().astype(np.uint8)}
            dd = out / "shape_latents" / SHAPE_NAME.format(res=r) / key
            saver.submit(save_npz, dd / "view00.npz", **pack)
            save_json(dd / "view00_scale.json", scale)
            recs[r].append({"sha256": key, "shape_latent_view00_encoded": True,
                            "shape_latent_tokens": int(len(pack["coords"])), "dual_grid_voxels": int(nv)})
        recs["rc"].append({"sha256": key, "cond_rendered": True})
        # stage 1 target: the 1024 latent cells (64^3) -> ss VAE
        c64 = None
        if 1024 in lat:
            c64 = lat[1024][0].coords[:, 1:].long()
        elif P["c64"] is not None:
            c64 = torch.from_numpy(P["c64"].astype(np.int64)).cuda()
            if "chk1024" in P["grids"]:
                vi, dv, it = (torch.from_numpy(x) for x in P["grids"].pop("chk1024"))
                ce = enc(*to_sparse(sp, torch, vi, dv, it)).coords[:, 1:].cpu().numpy()
                A, B = {tuple(x) for x in ce.tolist()}, {tuple(x) for x in P["c64"].tolist()}
                chk_rows.append(len(A ^ B))
                print(json.dumps({"ss_dg_check": key, "enc_cells": len(A), "dg_cells": len(B), "sym_diff": len(A ^ B)}),
                      flush=True)
        if c64 is not None:
            ss = torch.zeros(1, 1, 64, 64, 64, device="cuda")
            ss[0, 0, c64[:, 0], c64[:, 1], c64[:, 2]] = 1
            zs = ss_enc(ss, sample_posterior=False)
            dd = out / "ss_latents" / SS_NAME / key
            saver.submit(save_npz, dd / "view00.npz", z=zs[0].float().cpu().numpy())
            save_json(dd / "view00_scale.json", scale)
            recs["ss"].append({"sha256": key, "ss_latent_view00_encoded": True, "ss_cells_64": int(len(c64))})
        # P1 round trip / P2 alignment
        if key in rt_keys:
            (hv, hf), (ov, of) = P["hand"], P["obj"]
            gt_h, _ = surface(hv, hf, 20000, 0)
            gt_o, _ = surface(ov, of, 20000, 1)
            gt_p = gt_h if crop and crop["part"] == "hand" else gt_o
            r_row = {"key": key, "d": d, "L_n": L, "kind": row.kind, "grasp_obj": row.grasp_obj,
                     "bbox_gt": [g.min(0).round(4).tolist(), g.max(0).round(4).tolist()]}
            from scipy.spatial import cKDTree
            for r in res_list:
                dec.set_resolution(r)
                mo = dec(lat[r][0])
                mo = mo[0] if isinstance(mo, (list, tuple)) else mo
                mo = mo[0] if isinstance(mo, (list, tuple)) else mo
                dv_ = mo.vertices.float().cpu().numpy()
                df_ = mo.faces.long().cpu().numpy()
                r_row[f"bbox_dec_{r}"] = [dv_.min(0).round(4).tolist(), dv_.max(0).round(4).tolist()]
                pc, _ = surface(G.grid_to_cam(dv_, d, L) @ geo["R"], df_, 40000, 2)
                dh, do = cKDTree(gt_h).query(pc)[0], cKDTree(gt_o).query(pc)[0]
                ph, po = pc[dh <= do], pc[dh > do]
                parts = ((("part", pc, gt_p),) if crop else
                         (("soup", pc, np.r_[gt_h, gt_o]), ("hand", ph, gt_h), ("obj", po, gt_o)))
                for nm, pr, gt in parts:
                    if len(pr):
                        for kk, vv in fscores(pr * 1000, gt * 1000).items():
                            r_row[f"{nm}_{kk}_{r}"] = vv
                r_row[f"tokens_{r}"] = int(lat[r][0].feats.shape[0])
                if key in ov_keys and r == max(res_list):
                    # P2: decoded vertices through ProjGrid's fixed front camera vs GT soup through the real K
                    Sx = int(geo["N"]) if crop else int(row.S)
                    w = torch.tensor(dv_ @ G.R_PROJ.T * L, dtype=torch.float32)[None]
                    T = torch.tensor(G.front_transform_matrix(G.D_N))[None]
                    uv = project_points_to_image_batch(w, T, torch.tensor([cax]), Sx)[0][0].numpy()
                    V, K = P["V"], P["K"]
                    uv_gt = C.project(V, geo) if crop else (V @ K.T)[:, :2] / V[:, 2:3] + [row.pad_x, row.pad_y]
                    sd, sg = splat(uv, Sx, 2), splat(uv_gt, Sx, 2)
                    r_row["p2_iou"] = float((sd & sg).sum() / max((sd | sg).sum(), 1))
                    vis = np.asarray(Image.open(rc / key / "view00.png").convert("RGB")).copy()
                    vis[sg] = (0.5 * vis[sg] + [0, 120, 0]).astype(np.uint8)
                    vis[sd] = (0.5 * vis[sd] + [120, 0, 120]).astype(np.uint8)
                    Image.fromarray(vis).save(out / "p2" / f"{key}.jpg", quality=90)
            rt_rows.append(r_row)
            print(json.dumps({k: v for k, v in r_row.items() if "f@2" in k or "chamfer" in k or k == "p2_iou"}),
                  flush=True)
        n += 1
        if n <= 20:
            print(json.dumps({"timing": key, **{k: round(v, 3) if isinstance(v, float) else v for k, v in P["tm"].items()},
                              "gpu_s": round(time.time() - t_gpu, 3)}), flush=True)
        if n % 100 == 0 or n in (1, 10):
            print(f"{n} samples, {time.time() - t0:.0f}s", flush=True)
    pool.close()
    saver.shutdown(wait=True)
    # metadata.csv per sub-root
    pd.DataFrame(recs["rc"]).to_csv(rc / "metadata.csv", index=False)
    for r in res_list:
        if recs[r]:
            pd.DataFrame(recs[r]).to_csv(out / "shape_latents" / SHAPE_NAME.format(res=r) / "metadata.csv", index=False)
    if recs["ss"]:
        pd.DataFrame(recs["ss"]).to_csv(out / "ss_latents" / SS_NAME / "metadata.csv", index=False)
    if crop_recs:
        cg = pd.DataFrame(crop_recs)
        cg.to_parquet(out / "crop_geo.parquet")
    summ = {"split": a.split, "shard": a.shard, "crop": crop, "ss_dg_check_sym_diff": chk_rows, "filters": fstats, "encoded": n, "skipped": len(errs), "skip_examples": errs[:20], "seconds": time.time() - t0}
    for r in res_list:
        if recs[r]:
            t = pd.DataFrame(recs[r]).shape_latent_tokens
            summ[f"tokens_{r}"] = {f"p{p}": float(np.percentile(t, p)) for p in (1, 50, 99, 100)}
    if recs["ss"]:
        t = pd.DataFrame(recs["ss"]).ss_cells_64
        summ["ss_cells_64"] = {f"p{p}": float(np.percentile(t, p)) for p in (1, 50, 99, 100)}
    if crop_recs:
        summ["crop_side_mm"] = {f"p{p}": float(np.percentile(cg.crop_side_mm, p)) for p in (1, 10, 50, 90, 99)}
        summ["crop_vox32_mm"] = {f"p{p}": float(np.percentile(cg.crop_side_mm / 32, p)) for p in (10, 50, 90)}
    if rt_rows:
        rt = pd.DataFrame(rt_rows)
        rt.to_json(out / "p1_roundtrip.json", orient="records", indent=1)
        num = rt.select_dtypes("number")
        summ["p1_median"] = num.median().round(4).to_dict()
    (out / "encode_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
