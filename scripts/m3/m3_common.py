"""Shared core of the M3 real-data builders (build_ho3d.py, build_hoi4d.py, build_arctic.py; docs/m3_training_plan.md).

Every builder turns (image, camera, hand mesh, object mesh + pose) into the B0 sample contract that
scripts/b0/encode_b0.py reads, so the encoder and trainers need no per-dataset code:
  <key>.jpg   colour frame (downscaled so the long side <= --max-side; K scaled with it)
  <key>.png   8-bit label map: 0 background, 1 hand, 2 grasped object. Ray-cast modal masks (raycast.render) with every
              labelled mesh in the scene as an occluder (the other hand in ARCTIC / HOI4D), so the matte is exact for
              the labels; it is not a segmentation of the photo (label error shows up as matte error, G0 checks it)
  <key>.npz   hand_v (778,3) m and joints (21,3, mano_fit order: 16 regressed + 5 tips) m in the camera frame (OpenCV axes), side, K, obj_pose (3,4: object ->
              camera), and either ycb (YCB id, the DexYCB model set) or obj_v / obj_f (object frame, m)
Left hands stay left (the encoder takes the MANO faces of `side`, as DexYCB).
Index rows: the build_b0_dataset.py schema (d, geometry, contained, inside fractions, modal px, ...) plus dataset,
W, H, gt_box_hand, gt_box_obj (projected vertex boxes, full-resolution pixels of the stored image).
"""
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sight_of_hand.amodal import raycast
from sight_of_hand.b0 import geometry as G

BUCKET = "xray-hands"
PER_SHARD = 2000
N_SURF = 4000


def retry(fn, *a, tries=5, **k):
    """Call fn, retrying transient S3 / network errors with backoff."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 (botocore stream / connection errors have no common base)
            if i == tries - 1 or isinstance(e, (KeyError, ValueError)):
                raise
            time.sleep(2 ** i)


def s3_parquet(s3, key):
    return pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()))


def select_frames(s3, ds, split_of, stride, approach_frac, approach_mm, seed=0, grounded=None, audit=None,
                  val_stride=8):
    """Grounded clean contact hand-frames (every stride-th frame in train, every val_stride-th elsewhere) + approach hand-frames of the
    penetration audit (non-contact, hand within approach_mm), ~approach_frac of each split. split_of(seq) -> split or
    None (dropped). -> DataFrame seq, hand, frame, kind, split, min_sd_mm, pen_max_mm, contact (+ audit extras)."""
    grd = s3_parquet(s3, grounded or f"eval/{ds}/grounded_v1/original_pen2_gap2/index.parquet")
    aud = s3_parquet(s3, audit or f"eval/{ds}/penetration_v1/frames.parquet")
    sp = {q: split_of(q) for q in set(grd.seq) | set(aud.seq)}
    grd = grd.assign(split=grd.seq.map(sp), kind="contact")
    grd = grd[grd.split.notna()]
    con = grd[grd.frame % np.where(grd.split == "train", stride, val_stride) == 0]
    app = aud[(~aud.contact.astype(bool)) & (aud.min_sd_mm <= approach_mm)].assign(kind="approach")
    app = app.assign(split=app.seq.map(sp))
    app = app[app.split.notna()]
    if "grasp_obj_tracked" in app:
        app = app[app.grasp_obj_tracked.astype(bool)]
    rng = np.random.default_rng(seed)
    parts = [con]
    for s, g in app.groupby("split"):
        n_c = int((con.split == s).sum())
        n_a = int(round(n_c * approach_frac / (1 - approach_frac)))
        parts.append(g.iloc[np.sort(rng.choice(len(g), min(n_a, len(g)), replace=False))])
    base = ["seq", "hand", "frame", "kind", "split", "min_sd_mm", "pen_max_mm", "contact"]
    out = pd.concat(parts, ignore_index=True)
    return out[base + [c for c in out.columns if c not in base and c in grd.columns and c not in
                       ("dataset",)]].reset_index(drop=True)


TIPS = [745, 317, 444, 556, 673]  # sight_of_hand.b0.mano_fit.TIPS


def mano_joints(m, hv):
    """21 joints in mano_fit order (16 regressed + 5 tips) of MANO vertices (778,3); joint 0 = wrist."""
    J = np.asarray(m.J_regressor @ hv)
    return np.r_[J, hv[TIPS]]


def proj_box(V, K):
    z = V[:, 2]
    if (z <= 1e-3).any():
        return None
    p = (V @ K.T)[:, :2] / z[:, None]
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def surface_samples(V, F, n, rng):
    import trimesh
    m = trimesh.Trimesh(V, F, process=False)
    pts, _ = trimesh.sample.sample_surface(m, n, seed=int(rng.integers(1 << 31)))
    return pts


def inside_frac(P, K, W, H):
    z = P[:, 2]
    uv = (P @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    ok = (z > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return float(ok.mean())


def fit_image(img, K, max_side):
    """img: HxWx3 uint8 -> (jpg bytes, K, W, H), downscaled (area) so the long side <= max_side."""
    from PIL import Image
    H, W = img.shape[:2]
    s = min(1.0, max_side / max(H, W))
    K = np.array(K, np.float64)
    if s < 1.0:
        W2, H2 = int(round(W * s)), int(round(H * s))
        sx, sy = W2 / W, H2 / H
        img = np.asarray(Image.fromarray(img).resize((W2, H2), Image.BILINEAR if s > 0.5 else Image.BOX))
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5  # pixel-centre convention
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        W, H = W2, H2
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", quality=93)
    return b.getvalue(), K, W, H


class Writer:
    """Per-split tar shards <split>_<tag>_<k>.tar uploaded to {prefix}/shards/; rows -> {prefix}/parts/index_<tag>."""

    def __init__(self, s3, prefix, tag, work, dry=False):
        self.s3, self.prefix, self.tag, self.dry = s3, prefix, tag, dry
        self.work = Path(work) / tag
        self.work.mkdir(parents=True, exist_ok=True)
        self.writers, self.rows, self.skips, self.t0 = {}, [], {}, time.time()
        self.rng = np.random.default_rng(abs(hash(tag)) % (1 << 31))

    def _writer(self, split):
        w = self.writers.get(split)
        if w is None or w["n"] >= PER_SHARD:
            if w is not None:
                w["tar"].close()
                self._upload(w)
            k = 0 if w is None else w["k"] + 1
            name = f"{split}_{self.tag}_{k:03d}.tar"
            w = {"name": name, "k": k, "n": 0, "path": self.work / name}
            w["tar"] = tarfile.open(w["path"], "w")
            self.writers[split] = w
        return w

    def _upload(self, w):
        if not self.dry:
            self.s3.upload_file(str(w["path"]), BUCKET, f"{self.prefix}/shards/{w['name']}")
            w["path"].unlink()

    @staticmethod
    def _add(tf, name, data):
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    def skip(self, why):
        self.skips[why] = self.skips.get(why, 0) + 1

    def emit(self, key, split, img, K, hv, hf, side, ov, of, obj_pose, obj_ref, occluders=(), joints=None,
             max_side=1280, row=None):
        """img HxWx3 uint8 (undistorted pinhole, K); hv (778,3) / ov (n,3): camera frame, metres; hf / of faces;
        obj_pose (3,4) object -> camera; obj_ref: {"ycb": id} or {"obj_v": V0, "obj_f": F0} (object frame);
        occluders: [(V, F)] other labelled meshes in the camera frame. Returns True if written."""
        from PIL import Image
        jpg, K, W, H = fit_image(img, K, max_side)
        gbh, gbo = proj_box(hv, K), proj_box(ov, K)
        if gbh is None or gbo is None:
            return self.skip("behind camera")
        meshes = [(hv, hf), (ov, of)] + [tuple(o) for o in occluders]
        m = raycast.render(meshes, K, H, W, {"hand": 0, "obj": 1})
        hm, om = m["hand_modal"], m["obj_modal"]
        if hm.sum() == 0:
            return self.skip("hand not visible")
        lm = np.zeros((H, W), np.uint8)
        lm[hm] = 1
        lm[om] = 2
        if joints is None:
            joints = np.zeros((21, 3))
        d = float(joints[0, 2]) if np.any(joints) else float(hv[:, 2].mean())
        geo = G.frame_geometry(K, H, W, d)
        soup = np.concatenate([hv, ov])
        g = G.cam_to_grid(soup, d, geo["L_n"])
        hs = surface_samples(hv, hf, N_SURF, self.rng)
        os_ = surface_samples(ov, of, N_SURF, self.rng)
        c = soup.mean(0)
        r = {"key": key, "split": split, "side": side, "W": W, "H": H, **(row or {}),
             "d": d, "S": geo["S"], "pad_x": geo["pad_x"], "pad_y": geo["pad_y"], "fx": geo["fx"], "fy": geo["fy"],
             "camera_angle_x": geo["camera_angle_x"], "L_n": geo["L_n"],
             "gmin_x": g[:, 0].min(), "gmin_y": g[:, 1].min(), "gmin_z": g[:, 2].min(),
             "gmax_x": g[:, 0].max(), "gmax_y": g[:, 1].max(), "gmax_z": g[:, 2].max(),
             "g_absmax": float(np.abs(g).max()), "contained": G.contained(g, 2.0 / 1024),
             "lat_x_n": float(c[0] / c[2]), "lat_y_n": float(c[1] / c[2]), "soup_z_n": float(c[2] / d),
             "hand_inside_frac": inside_frac(hs, K, W, H), "obj_inside_frac": inside_frac(os_, K, W, H),
             "hand_modal_px": int(hm.sum()), "obj_modal_px": int(om.sum()),
             "hand_amodal_px": int(m["hand_amodal"].sum()), "obj_amodal_px": int(m["obj_amodal"].sum()),
             "hand_extent_m": float(np.linalg.norm(hv.max(0) - hv.min(0))),
             "hand_px": float(np.ptp((hv @ K.T)[:, :2] / hv[:, 2:3], axis=0).max()),
             "gt_box_hand": gbh, "gt_box_obj": gbo}
        w = self._writer(split)
        self._add(w["tar"], key + ".jpg", jpg)
        b = io.BytesIO()
        Image.fromarray(lm).save(b, "PNG")
        self._add(w["tar"], key + ".png", b.getvalue())
        b = io.BytesIO()
        extra = {k: v for k, v in obj_ref.items()}
        if "obj_v" in extra:
            extra["obj_v"] = np.asarray(extra["obj_v"], np.float32)
            extra["obj_f"] = np.asarray(extra["obj_f"], np.int32)
        np.savez_compressed(b, hand_v=hv.astype(np.float32), joints=np.asarray(joints, np.float32),
                            obj_pose=np.asarray(obj_pose, np.float32), K=K, side=side, **extra)
        self._add(w["tar"], key + ".npz", b.getvalue())
        w["n"] += 1
        self.rows.append({**r, "shard": w["name"]})
        return True

    def close(self):
        for w in self.writers.values():
            w["tar"].close()
            self._upload(w)
        df = pd.DataFrame(self.rows)
        part = self.work / f"index_{self.tag}.parquet"
        df.to_parquet(part)
        if not self.dry:
            self.s3.upload_file(str(part), BUCKET, f"{self.prefix}/parts/index_{self.tag}.parquet")
            self.s3.put_object(Bucket=BUCKET, Key=f"{self.prefix}/parts/skips_{self.tag}.json",
                               Body=json.dumps(self.skips).encode())
        return df


def merge_index(s3, prefix):
    """parts/index_*.parquet -> index.parquet + p0_summary.json (with skip counts)."""
    parts, skips = [], {}
    pg = s3.get_paginator("list_objects_v2")
    for page in pg.paginate(Bucket=BUCKET, Prefix=f"{prefix}/parts/"):
        for o in page.get("Contents", []):
            if o["Key"].endswith(".parquet"):
                parts.append(s3_parquet(s3, o["Key"]))
            elif o["Key"].endswith(".json"):
                for k, v in json.loads(s3.get_object(Bucket=BUCKET, Key=o["Key"])["Body"].read()).items():
                    skips[k] = skips.get(k, 0) + v
    idx = pd.concat(parts, ignore_index=True)
    b = io.BytesIO()
    idx.to_parquet(b)
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/index.parquet", Body=b.getvalue())
    summ = p0_summary(idx)
    summ["skipped"] = skips
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/p0_summary.json", Body=json.dumps(summ, indent=1).encode())
    return idx, summ


def p0_summary(idx):
    q = lambda s: {f"p{p}": float(np.nanpercentile(s, p)) for p in (1, 5, 25, 50, 75, 95, 99)}  # noqa: E731
    vis_h = idx.hand_modal_px / idx.hand_amodal_px.clip(lower=1)
    vis_o = idx.obj_modal_px / idx.obj_amodal_px.clip(lower=1)
    return {"images": int(len(idx)), "by_split_kind": idx.groupby(["split", "kind"]).size().rename("n").reset_index()
            .to_dict("records"),
            "d_m": q(idx.d), "L_n": q(idx.L_n), "g_absmax": q(idx.g_absmax), "hand_px": q(idx.hand_px),
            "hand_extent_m": q(idx.hand_extent_m), "hand_visible_frac": q(vis_h), "obj_visible_frac": q(vis_o),
            "image_W": q(idx.W),
            "pass": {"contained": float(idx.contained.mean()),
                     "hand_inside_ge_0.5": float((idx.hand_inside_frac >= 0.5).mean()),
                     "obj_inside_ge_0.5": float((idx.obj_inside_frac >= 0.5).mean()),
                     "obj_modal_gt0": float((idx.obj_modal_px > 0).mean())}}


def overlay(jpg, png, npz_bytes, mano_faces, out, obj_mesh=None):
    """G0 check image: photo | label map tint | projected hand vertices + object vertices."""
    from PIL import Image, ImageDraw
    img = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")).astype(np.float32)
    lab = np.asarray(Image.open(io.BytesIO(png)))
    tint = img.copy()
    tint[lab == 1] = 0.45 * tint[lab == 1] + 0.55 * np.array([255, 60, 60])
    tint[lab == 2] = 0.45 * tint[lab == 2] + 0.55 * np.array([60, 140, 255])
    z = np.load(io.BytesIO(npz_bytes))
    K = z["K"]
    pts = Image.fromarray(img.astype(np.uint8))
    dr = ImageDraw.Draw(pts)
    for V, col in ((z["hand_v"], (255, 40, 40)), (obj_mesh, (40, 160, 255))):
        if V is None:
            continue
        p = (V @ K.T)[:, :2] / V[:, 2:3]
        for x, y in p[:: max(1, len(p) // 1500)]:
            dr.point((float(x), float(y)), fill=col)
    row = np.concatenate([img, tint, np.asarray(pts, np.float32)], 1).astype(np.uint8)
    Image.fromarray(row).save(out, quality=85)
