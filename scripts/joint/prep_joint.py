"""Joint-flow data prep (GPU, light pod; no Pixal3D): per DexYCB s0 sample, the hand side of the joint model and the
object crop geometry for the object encoding.

Per kept sample (encode_b0's filters, so the keys match the object encodings):
  boxes   GT amodal boxes = the projected GT hand / object vertices' bounding boxes, clipped to the frame. Train: a GT
          box with an error resampled from the prompted head v2's measured box errors (sight_of_hand.joint.boxcrop.
          jitter_box_empirical; --jitter). Val: the deployed boxes (INSID3 -> head v2, probability 0.3; --val-boxes)
          where present, else a jittered GT box (box_src records which).
  crops   object: box_crop(box, K, r_o, --obj-pad, 512), r_o = the GT object centre distance (oracle depth, as C1);
          written as crop records for encode_b0.py --crop-geo. Hand: box_crop(box, K, r_h, --hand-pad, 256), the frame
          resampled into it, flipped for a left hand (HaMeR predicts right hands).
  hand    GT state (sight_of_hand.joint.hand): DexYCB's own MANO parameters (labels pose_m + the subject betas), moved
          into the hand crop frame (rotation R_h, mirror for a left hand). Left hands: the mirrored left MANO equals the
          right MANO with mirrored rotations except for MANO's unmirrored left shape blend shapes, so the state is refit
          from the exact mirrored rotations and the residual is recorded (gt_err_mm). HaMeR's ViT tokens (fp16) and its own
          prediction (the head at initialization: rung (a)) with MPJPE / PA-MPJPE against GT.
  object  2048 GT object surface points + normals, camera frame (penetration loss).
--pads (val): HaMeR's zero-shot MPJPE for several hand-crop pads; the outputs keep the best pad's crops.

Outputs ($OUT): hand_<split>/<key>.npz, meta_<split>.parquet, obj_geo_<split>.parquet, pads_<split>.json,
state_stats.json (train: per-dimension mean / std of the GT state).

    python prep_joint.py --split val --data /workspace/data --hamer /workspace/hamer --val-boxes v2/eval_rows.parquet \\
        --jitter jitter.json --pads 1.5,2.0,2.5 --out /workspace/jp
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from sight_of_hand.amodal.dexycb import YCB  # noqa: E402
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.joint import boxcrop as BC  # noqa: E402

BUCKET = "xray-hands"
H_IMG, W_IMG = 480, 640
_W = {}


def apply_filters(idx, split, d_min=None, d_max=None, min_inside=0.5):
    """encode_b0.apply_filters (copied: encode_b0 imports the Pixal3D stack's helpers lazily, but keep this light)."""
    tr = idx[idx.split == "train"]
    d_min = d_min if d_min is not None else float(np.percentile(tr.d, 0.5))
    d_max = d_max if d_max is not None else float(np.percentile(tr.d, 99.5))
    x = idx[idx.split == split]
    x = x[x.contained & (x.hand_inside_frac >= min_inside) & (x.obj_inside_frac >= min_inside)
          & (x.d >= d_min) & (x.d <= d_max) & ((x.hand_modal_px + x.obj_modal_px) > 0)]
    return x


def proj_box(V, K):
    uv = (V @ K.T)[:, :2] / V[:, 2:3]
    x0, y0 = np.clip(uv.min(0), 0, [W_IMG, H_IMG])
    x1, y1 = np.clip(uv.max(0), 0, [W_IMG, H_IMG])
    return (float(x0), float(y0), float(x1), float(y1)) if x1 - x0 > 1 and y1 - y0 > 1 else None


def _winit(data, cfg):
    import trimesh  # noqa: F401  (warm the import in each worker)
    _W.update(root=Path(data) / "dexycb" / "models", ycb={}, **cfg)


def _obj(yid):
    if yid not in _W["ycb"]:
        import trimesh
        m = trimesh.load(_W["root"] / YCB[yid] / "textured_simple.obj", process=False, force="mesh")
        _W["ycb"][yid] = m
    return _W["ycb"][yid]


def work(job):
    """CPU per sample: boxes, crop geometry, hand crop images (one per pad), object surface samples."""
    import trimesh
    key, f, box_v2 = job
    try:
        z = np.load(io.BytesIO(f["npz"]))
        K = z["K"].astype(np.float64)
        hv = z["hand_v"].astype(np.float64)
        m = _obj(int(z["ycb"]))
        P = z["obj_pose"].astype(np.float64)
        ov = np.asarray(m.vertices, np.float64) @ P[:, :3].T + P[:, 3]
        rng = np.random.default_rng(zlib.crc32(key.encode()))  # per-key, reproducible across processes
        gb = {"hand": proj_box(hv, K), "obj": proj_box(ov, K)}
        if gb["hand"] is None or gb["obj"] is None:
            return key, None, "empty GT box"
        boxes, src = {}, {}
        for p in ("hand", "obj"):
            b2 = (box_v2 or {}).get(p)
            if b2 is not None:
                boxes[p], src[p] = tuple(float(x) for x in b2), "v2"
            else:
                boxes[p], src[p] = BC.jitter_box_empirical(gb[p], rng, _W["jitter"][p]), "jitter"
        r_h, r_o = BC.part_distance(hv), BC.part_distance(ov)
        go = BC.box_crop(boxes["obj"], K, r_o, _W["obj_pad"], 512)
        left = str(z["side"]) == "left"
        rgb = np.asarray(Image.open(io.BytesIO(f["jpg"])).convert("RGB"))
        crops, geos = {}, {}
        for pad in _W["pads"]:
            gh = BC.box_crop(boxes["hand"], K, r_h, pad, 256)
            im = C.crop_image(rgb, K, gh)
            crops[pad] = np.ascontiguousarray(im[:, ::-1]) if left else im
            geos[pad] = gh
        tm = trimesh.Trimesh(ov, np.asarray(m.faces), process=False)
        pts, fi = trimesh.sample.sample_surface(tm, 2048, seed=0)
        nrm = np.asarray(tm.face_normals)[fi]
        # object fully inside its cube? (train keys outside are skipped by the encoder anyway)
        g = C.cam_to_grid(ov, go)
        return key, {"K": K, "hv": hv, "side": str(z["side"]), "boxes": boxes, "src": src, "gt_boxes": gb,
                     "r_h": r_h, "r_o": r_o, "geo_o": go, "geo_h": geos, "crops": crops,
                     "obj_pts": pts.astype(np.float32), "obj_nrm": nrm.astype(np.float32),
                     "obj_in_cube": bool(np.abs(g).max() <= 0.5)}, None
    except Exception as e:
        return key, None, repr(e)[:300]


def load_labels(droot, rows):
    """pose_m (51) per key and betas (10) per sequence, from the per-camera DexYCB labels."""
    import yaml

    class L(yaml.SafeLoader):
        pass
    L.add_constructor("tag:yaml.org,2002:python/tuple", lambda ld, node: ld.construct_sequence(node))
    betas, pose = {}, {}
    for seq in rows.seq.unique():
        mt = yaml.load(open(droot / seq / "meta.yml"), Loader=L)
        calib = mt["mano_calib"][0]
        betas[seq] = np.array(yaml.load(open(droot / "calibration" / f"mano_{calib}" / "mano.yml"), Loader=L)["betas"],
                              np.float64)
    for r in rows.itertuples():
        pose[r.key] = np.load(droot / r.seq / str(r.serial) / f"labels_{int(r.frame):06d}.npz")["pose_m"][0]
    return pose, betas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--data", default="/workspace/data", help="dexycb/ (labels, calibration, models) and mano/")
    ap.add_argument("--hamer", required=True, help="dir with hamer.ckpt and mano_mean_params.npz")
    ap.add_argument("--val-boxes", help="head v2 eval rows (train_prompted.py --eval-only) for the deployed boxes")
    ap.add_argument("--jitter", required=True)
    ap.add_argument("--pads", default="2.0", help="hand crop pads; several: keep the one with the lowest HaMeR MPJPE")
    ap.add_argument("--obj-pad", type=float, default=1.5)
    ap.add_argument("--keys", help="restrict to these keys")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subject", help="restrict to one subject (smoke test with that subject's labels only)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    import torch
    from sight_of_hand.joint import hamer_head as HH
    from sight_of_hand.joint import hand as H
    t0 = time.time()
    s3 = boto3.client("s3")
    out = Path(a.out)
    hd = out / f"hand_{a.split}"
    hd.mkdir(parents=True, exist_ok=True)
    pads = [float(x) for x in a.pads.split(",")]
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    rows = apply_filters(idx, a.split)
    if a.keys:
        rows = rows[rows.key.isin(set(Path(a.keys).read_text().split()))]
    if a.subject:
        rows = rows[rows.seq.str.startswith(a.subject + "/")]
    if a.limit:
        rows = rows.head(a.limit)
    rows = rows.set_index("key", drop=False)
    print(f"{a.split}: {len(rows)} samples", flush=True)
    v2 = {}
    if a.val_boxes:
        e = pd.read_parquet(a.val_boxes)
        e = e[e.prompt == "insid3"]
        for r in e.itertuples():
            if r.box_t03 is not None:
                v2.setdefault(r.key, {})[r.part] = tuple(r.box_t03)
        print(f"deployed boxes for {len(v2)} keys", flush=True)
    jitter = json.load(open(a.jitter))
    pose_m, betas_seq = load_labels(Path(a.data) / "dexycb", rows)
    print(f"labels loaded, {time.time() - t0:.0f}s", flush=True)

    dev = "cuda"
    mdir = Path(a.data) / "mano" / "mano_v1_2" / "models"
    mano = {s: H.ManoR(mdir, s).to(dev) for s in ("right", "left")}
    bb, head = HH.load_hamer(Path(a.hamer) / "hamer.ckpt", Path(a.hamer) / "mano_mean_params.npz")
    bb = bb.to(dev).half()
    flow = HH.HandFlowHead(dict(np.load(Path(a.hamer) / "mano_mean_params.npz")), H.Normalizer()).to(dev).eval()
    flow.head.load_state_dict(head.state_dict())

    def jobs():
        for sh in sorted(rows.shard.unique()):
            body = io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/shards/{sh}")["Body"].read())
            mem = {}
            with tarfile.open(fileobj=body) as tf:
                for m in tf:
                    k, ext = m.name.rsplit(".", 1)
                    if k in rows.index and ext in ("jpg", "npz"):
                        mem.setdefault(k, {})[ext] = tf.extractfile(m).read()
            print(f"shard {sh}: {len(mem)}, {time.time() - t0:.0f}s", flush=True)
            for k, f in mem.items():
                yield k, f, v2.get(k)

    pool = get_context("spawn").Pool(a.workers, initializer=_winit,
                                      initargs=(a.data, {"jitter": jitter, "obj_pad": a.obj_pad, "pads": pads}))
    Mm = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=dev))
    recs, geo_rows, errs, buf = [], [], [], []
    keep = {p: [] for p in pads}  # per pad: (key, tokens, state, hamer state, metrics) kept in memory until the choice
    saver = ThreadPoolExecutor(8)

    def flush(buf):
        B = len(buf)
        keys = [k for k, _ in buf]
        P = [p for _, p in buf]
        left = torch.tensor([p["side"] == "left" for p in P], device=dev)
        pm = torch.tensor(np.stack([pose_m[k] for k in keys]), dtype=torch.float32, device=dev)
        be = torch.tensor(np.stack([betas_seq[rows.loc[k, "seq"]] for k in keys]), dtype=torch.float32, device=dev)
        hv = torch.tensor(np.stack([p["hv"] for p in P]), dtype=torch.float32, device=dev)
        # DexYCB's own MANO, per side, camera frame
        Rs = torch.zeros(B, 16, 3, 3, device=dev)
        wr = torch.zeros(B, 3, device=dev)
        vcam = torch.zeros(B, 778, 3, device=dev)
        for s in ("right", "left"):
            sel = (left if s == "left" else ~left).nonzero()[:, 0]
            if len(sel) == 0:
                continue
            ms = mano[s]
            v, j = ms(pm[sel, :3], pm[sel, 3:48], be[sel], pm[sel, 48:51])
            Rs[sel], wr[sel], vcam[sel] = ms.pca_to_rotmats(pm[sel, :3], pm[sel, 3:48]), j[:, 0], v
        label_err = (vcam - hv).norm(dim=-1).mean(1) * 1000
        r_h = torch.tensor([p["r_h"] for p in P], dtype=torch.float32, device=dev)
        for pad in pads:
            Rh = torch.tensor(np.stack([p["geo_h"][pad]["R"] for p in P]), dtype=torch.float32, device=dev)
            Lh = torch.tensor([p["geo_h"][pad]["L_n"] for p in P], dtype=torch.float32, device=dev)
            S = torch.where(left.view(B, 1, 1), Mm.expand(B, 3, 3), torch.eye(3, device=dev).expand(B, 3, 3))
            go = S @ Rh @ Rs[:, 0] @ S
            Rj = S[:, None] @ Rs[:, 1:] @ S[:, None]
            R16 = torch.cat([go[:, None], Rj], 1)
            wrist = torch.einsum("bij,bj->bi", S @ Rh, wr)
            target = H.camera_to_crop(hv, Rh, left)  # GT vertices in the (mirrored) crop frame
            state = H.params_to_state(R16, be, wrist, r_h)
            if left.any():  # mirrored left hands: refit the whole state from the exact mirrored rotations
                sel = left.nonzero()[:, 0]
                x = state[sel].clone().requires_grad_(True)
                opt = torch.optim.Adam([x], lr=0.01)
                for _ in range(300):
                    vv, _ = H.state_to_mesh(x, mano["right"], r_h[sel])
                    lo = ((vv - target[sel]) ** 2).sum(-1).mean()
                    opt.zero_grad()
                    lo.backward()
                    opt.step()
                state = state.clone()
                state[sel] = x.detach()
            vs, js = H.state_to_mesh(state, mano["right"], r_h)
            gt_err = (vs - target).norm(dim=-1).mean(1) * 1000
            gt_j = torch.cat([torch.einsum("jv,bvc->bjc", mano["right"].J_regressor, target), target[:, H.TIPS]], 1)
            crops = torch.tensor(np.stack([p["crops"][pad] for p in P]), device=dev)
            with torch.no_grad():
                tok = HH.backbone_tokens(bb, crops).half()
                R, bt, cam = flow.raw(tok.float())
                hs = HH.hamer_to_state(R, bt, cam, mano["right"], Lh, r_h)
                _, hj = H.state_to_mesh(hs, mano["right"], r_h)
                mp = H.mpjpe(hj, gt_j) * 1000
                pa = H.pa_mpjpe(hj, gt_j) * 1000
            for i, k in enumerate(keys):
                keep[pad].append((k, tok[i].cpu().numpy(), state[i].detach().cpu().numpy(), hs[i].cpu().numpy(),
                                  {"hamer_mpjpe": float(mp[i]), "hamer_pa_mpjpe": float(pa[i]),
                                   "gt_err_mm": float(gt_err[i]), "label_err_mm": float(label_err[i])}))
        for k, p in zip(keys, P):
            recs.append({"key": k, "side": p["side"], "r_h": p["r_h"], "r_o": p["r_o"],
                         "obj_in_cube": p["obj_in_cube"], "box_src_hand": p["src"]["hand"], "box_src_obj": p["src"]["obj"],
                         **{f"box_{q}": list(p["boxes"][q]) for q in ("hand", "obj")},
                         **{f"gt_box_{q}": list(p["gt_boxes"][q]) for q in ("hand", "obj")}})
            geo_rows.append({"key": k, **C.to_record(p["geo_o"])})
            side_np[k] = {"obj_pts": p["obj_pts"], "obj_nrm": p["obj_nrm"], "geo_o": p["geo_o"], "geo_h": p["geo_h"],
                          "side": p["side"], "K": p["K"]}

    side_np = {}
    n = 0
    for key, Pp, err in pool.imap_unordered(work, jobs(), chunksize=8):
        if Pp is None:
            errs.append((key, err))
            continue
        buf.append((key, Pp))
        if len(buf) >= a.batch:
            flush(buf)
            n += len(buf)
            buf = []
            if n % (a.batch * 20) == 0:
                print(f"{n}/{len(rows)}, {time.time() - t0:.0f}s", flush=True)
    if buf:
        flush(buf)
    pool.close()
    # pad choice (val) and outputs
    pm_by_pad = {p: float(np.mean([m["hamer_mpjpe"] for *_, m in keep[p]])) for p in pads}
    best = min(pads, key=lambda p: pm_by_pad[p])
    json.dump({"mpjpe_by_pad": pm_by_pad, "pa_by_pad": {p: float(np.mean([m["hamer_pa_mpjpe"] for *_, m in keep[p]]))
                                                         for p in pads},
               "best": best, "n": len(keep[best])}, open(out / f"pads_{a.split}.json", "w"), indent=1)
    print("HaMeR zero-shot MPJPE by hand pad:", pm_by_pad, "-> best", best, flush=True)
    met = {}

    def save(item):
        k, tok, st, hs, m = item
        sn = side_np[k]
        gh = sn["geo_h"][best]
        np.savez(hd / f"{k}.npz", tokens=tok, state=st.astype(np.float32), hamer_state=hs.astype(np.float32),
                 R_h=gh["R"].astype(np.float32), r_h=np.float32(gh["r"]), L_h=np.float32(gh["L_n"]),
                 left=np.bool_(sn["side"] == "left"), R_o=sn["geo_o"]["R"].astype(np.float32),
                 r_o=np.float32(sn["geo_o"]["r"]), L_o=np.float32(sn["geo_o"]["L_n"]), obj_pts=sn["obj_pts"],
                 obj_nrm=sn["obj_nrm"])
    list(saver.map(save, keep[best]))
    for k, _, _, _, m in keep[best]:
        met[k] = m
    meta = pd.DataFrame(recs)
    meta = meta.join(pd.DataFrame.from_dict(met, orient="index"), on="key")
    meta["hand_pad"] = best
    meta.to_parquet(out / f"meta_{a.split}.parquet")
    pd.DataFrame(geo_rows).to_parquet(out / f"obj_geo_{a.split}.parquet")
    if a.split == "train":
        S_ = np.stack([st for _, _, st, _, _ in keep[best]])
        json.dump({"mean": S_.mean(0).tolist(), "std": np.maximum(S_.std(0), 1e-3).tolist(), "n": len(S_)},
                  open(out / "state_stats.json", "w"))
    summ = {"split": a.split, "n": len(meta), "errors": len(errs), "error_examples": errs[:10],
            "label_err_mm_p99": float(meta.label_err_mm.quantile(0.99)), "gt_err_mm_mean": float(meta.gt_err_mm.mean()),
            "gt_err_mm_p99": float(meta.gt_err_mm.quantile(0.99)), "hamer_mpjpe": float(meta.hamer_mpjpe.mean()),
            "hamer_pa_mpjpe": float(meta.hamer_pa_mpjpe.mean()), "obj_in_cube": float(meta.obj_in_cube.mean()),
            "box_src": meta.box_src_hand.value_counts().to_dict(), "seconds": time.time() - t0}
    json.dump(summ, open(out / f"summary_{a.split}.json", "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
