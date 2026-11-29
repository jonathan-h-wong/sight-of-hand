"""C1 evaluation: per-part crop cubes (hand, object) with interchangeable LoRAs, on the B0 val frames. GPU; run from a
Pixal3D checkout. Oracle matte and oracle crop (the GT part's padded bounding cube), GT centre distance for metres --
the same oracles as the B0 rows (oracle matte, GT wrist depth).

Per val frame (eval_b0's stratified + paired set, stress frames excluded: they are not encoded) and per part:
  image   the encoded crop (renders_cond/<key>/view00.png, RGB x alpha on black, as eval_b0's oracle matte)
  camera  camera_angle_x / mesh_scale of the crop (view00_scale.json), distance 1
  ss          stage 1 -> 64^3 occupancy in the crop grid: IoU / precision / recall vs the crop GT cells
  gt512       stage 2 (512) on the GT crop 32^3 coordinates -> mesh
  cascade512  stage 1 -> 32^3 (max-pool) -> stage 2 (512) -> mesh
Metrics (camera mm, GT surfaces 20K points per part):
  part    the part's mesh vs that part's GT (no oracle split: the hand LoRA's output is the hand)
  soup    hand + object meshes merged, 40K area-weighted samples, vs the GT soup (20K + 20K) -- B0's soup metric
  b0grid  ss occupancy of both parts mapped into the B0 cube's 64^3 grid (cell centres -> camera -> B0 grid), union,
          IoU vs B0's GT cells: the B0 ss/iou on the same grid
Rows: (key, part in hand|obj|soup, mode) in rows.parquet.
--offaxis: the C1 "unwarped" variant (sight_of_hand.b0.offaxis): same cube and latents, but the image is B0's padded
original frame (--val-b0 renders_cond) with its camera_angle_x, and ProjGrid gets the real camera's off-axis pose.
--parts: evaluate only these parts (soup rows need both).

    python eval_crop.py --val-hand /workspace/ch/val --val-obj /workspace/co/val --val-b0 /workspace/b0/val \\
        --lora-ss-hand h_ss.pt --lora-512-hand h_512.pt --lora-ss-obj o_ss.pt --lora-512-obj o_512.pt --out out/
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0 import geometry as G  # noqa: E402
from sight_of_hand.b0 import lora  # noqa: E402
from encode_b0 import Meshes, apply_filters, surface  # noqa: E402
from eval_b0 import BUCKET, TAUS_MM, build_pipeline, fs, load_sample_raw, pick_eval_set  # noqa: E402

LAT = "shape_latents/shape_enc_next_dc_f16c32_fp16_{res}_view"


def crop_input(val, key, img_root=None):
    """image (RGB x alpha on black) + crop geometry; img_root: take the image from another encoding (B0 frames)"""
    im = np.asarray(Image.open(Path(img_root or val) / "renders_cond" / key / "view00.png")).astype(np.float32)
    rgb = im[..., :3] * (im[..., 3:] / 255.0)
    geo = C.from_record(json.loads((Path(val) / LAT.format(res=512) / key / "view00_scale.json").read_text()))
    if img_root:
        geo["image_camera_angle_x"] = float(json.loads((Path(img_root) / "renders_cond" / key / "transforms.json")
                                                       .read_text())["camera_angle_x"])
    return Image.fromarray(rgb.astype(np.uint8)), geo


def occ_cells(c, R):
    g = np.zeros((R,) * 3, bool)
    if len(c):
        g[tuple(np.asarray(c, int).T)] = True
    return g


def mesh_cam(mesh, geo):
    V = C.grid_to_cam(mesh.vertices.float().cpu().numpy(), geo)
    return V, mesh.faces.long().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-hand", required=True)
    ap.add_argument("--val-obj", required=True)
    ap.add_argument("--val-b0", required=True, help="B0 val encoding (GT 64^3 cells of the B0 cube)")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--amodal-index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--row", default="c1")
    for p in ("hand", "obj"):
        ap.add_argument(f"--lora-ss-{p}")
        ap.add_argument(f"--lora-512-{p}")
    ap.add_argument("--parts", default="hand,obj")
    ap.add_argument("--offaxis", action="store_true")
    ap.add_argument("--amodal-cond", type=int, default=0, help="stage 1 LoRAs carry the amodal mask branch (C_mask)")
    ap.add_argument("--mask-source", default="pred", choices=["pred", "gt", "none"],
                    help="renders_cond/<key>/view00_mask.png (pred) or view00_mask_gt.png (gt); none = zeros")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--modes", default="ss,gt512,cascade512")
    ap.add_argument("--n-strat", type=int, default=200)
    ap.add_argument("--n-paired", type=int, default=25)
    ap.add_argument("--min-inside", type=float, default=0.5)
    ap.add_argument("--d-min", type=float)
    ap.add_argument("--d-max", type=float)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=int, default=7, help="save meshes for every k-th frame (0 = off)")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    a.n_stress = 0
    import boto3
    import torch
    sys.path.insert(0, os.environ.get("PX", "."))
    torch.set_grad_enabled(False)
    s3 = boto3.client("s3")
    out = Path(a.out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    vals = {"hand": Path(a.val_hand), "obj": Path(a.val_obj)}
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    kept, _ = apply_filters(idx, "val", a)
    enc = lambda v, k: (v / LAT.format(res=1024) / k).exists()  # noqa: E731
    kept = kept[[enc(Path(a.val_b0), k) and all(enc(vals[p], k) for p in a.parts.split(",")) for k in kept.key]]
    vidx, sets = pick_eval_set(idx, set(kept.key), a)
    keys = list(sets)
    si, sn = map(int, a.shard.split("/"))
    keys = keys[si::sn]
    print(f"eval set: {pd.Series(sets).value_counts().to_dict()}; this shard {len(keys)}", flush=True)
    meshes = Meshes(a.data)
    parts = a.parts.split(",")
    a.lora_ss, a.lora_512, a.lora_1024 = getattr(a, f"lora_ss_{parts[0]}"), getattr(a, f"lora_512_{parts[0]}"), None
    pipe = build_pipeline(a)  # LoRA injected; per-part weights swapped below
    if a.offaxis:
        from sight_of_hand.b0 import offaxis as O
        O.install()
    sds = {p: {"sparse_structure_flow_model": torch.load(getattr(a, f"lora_ss_{p}"), map_location="cuda"),
               "shape_slat_flow_model_512": torch.load(getattr(a, f"lora_512_{p}"), map_location="cuda")}
           for p in parts}
    modes = a.modes.split(",")
    rows, t0, done = [], time.time(), 0
    for sh, ks in vidx.loc[keys].groupby("shard").apply(lambda g: list(g.index)).to_dict().items():
        raw = load_sample_raw(s3, a.prefix, sh, set(ks))
        for key in ks:
            if key not in raw:
                continue
            row = vidx.loc[key]
            z = np.load(io.BytesIO(raw[key]["npz"]))
            _, _, _, (hv, hf), (ov, of) = meshes.soup(z)
            gt = {"hand": surface(hv, hf, 20000, 0)[0] * 1000, "obj": surface(ov, of, 20000, 1)[0] * 1000}
            base = {"key": key, "set": sets[key], "kind": row.kind, "grasp_obj": row.grasp_obj, "d": float(row.d),
                    "occ_bin": str(row.occ_bin), "hand_hidden": float(row.hand_hidden), "row": a.row}
            b0c = np.load(Path(a.val_b0) / LAT.format(res=1024) / key / "view00.npz")["coords"]
            b0gt = occ_cells(b0c, 64)
            pred_mesh = {m: {} for m in modes}
            b0pred = np.zeros((64,) * 3, bool)
            save = a.save_every and done % a.save_every == 0
            for part in parts:
                for mk, sd in sds[part].items():
                    lora.load_lora(pipe.models[mk], sd)
                image, geo = crop_input(vals[part], key, a.val_b0 if a.offaxis else None)
                cax = geo["image_camera_angle_x"] if a.offaxis else geo["camera_angle_x"]
                cam = dict(camera_angle_x=cax, distance=G.D_N, mesh_scale=geo["mesh_scale"])
                if a.offaxis:
                    O.set_pose(O.c2w(geo["R"]))
                torch.manual_seed(a.seed)
                if a.amodal_cond:  # stage 1 only: the mask rides on proj for this call, then is cleared
                    from sight_of_hand.b0 import amodal_cond as AC
                    mp = vals[part] / "renders_cond" / key / ("view00_mask_gt.png" if a.mask_source == "gt" else "view00_mask.png")
                    m = AC.load_mask_png(mp, torch) if (a.mask_source != "none" and mp.exists()) else torch.zeros(a.amodal_cond, 512, 512)
                    AC.set_mask(m[None].cuda())
                cond_ss = pipe.get_proj_cond_ss([image], **cam)
                if a.amodal_cond:
                    AC.clear_mask()
                for mode in modes:
                    r = {**base, "part": part, "mode": mode, "crop_side_mm": geo["side_mm"]}
                    tt = time.time()
                    try:
                        if mode == "ss":
                            gtc = np.load(vals[part] / LAT.format(res=1024) / key / "view00.npz")["coords"]
                            torch.manual_seed(a.seed)
                            fm = pipe.models["sparse_structure_flow_model"]
                            noise = torch.randn(1, fm.in_channels, *[fm.resolution] * 3, device="cuda")
                            zs = pipe.sparse_structure_sampler.sample(fm, noise, **cond_ss,
                                                                      **pipe.sparse_structure_sampler_params).samples
                            occ = (pipe.models["sparse_structure_decoder"](zs) > 0)[0, 0].cpu().numpy()
                            gtg = occ_cells(gtc, 64)
                            i = (occ & gtg).sum()
                            r.update({"ss/iou": i / max((occ | gtg).sum(), 1), "ss/precision": i / max(occ.sum(), 1),
                                      "ss/recall": i / max(gtg.sum(), 1), "ss/n_pred": int(occ.sum()),
                                      "ss/n_gt": int(gtg.sum())})
                            # occupied crop cells -> camera -> B0 64^3 cells (crop cells are ~5x finer: centres suffice)
                            pc = C.grid_to_cam((np.argwhere(occ) + 0.5) / 64 - 0.5, geo)
                            gb = np.floor((G.cam_to_grid(pc, float(row.d), float(row.L_n)) + 0.5) * 64).astype(int)
                            gb = gb[((gb >= 0) & (gb < 64)).all(1)]
                            b0pred[tuple(gb.T)] = True
                            rows.append(r)
                            continue
                        if mode == "gt512":
                            c32 = np.load(vals[part] / LAT.format(res=512) / key / "view00.npz")["coords"]
                            coords = torch.cat([torch.zeros(len(c32), 1, dtype=torch.int32),
                                                torch.from_numpy(c32.astype(np.int32))], 1).cuda()
                        else:  # cascade512
                            torch.manual_seed(a.seed)
                            coords = pipe.sample_sparse_structure(cond_ss, 32, 1)
                        r["n_coords32"] = int(len(coords))
                        cl = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [image], coords, **cam)
                        torch.manual_seed(a.seed)
                        slat = pipe.sample_shape_slat(cl, pipe.models["shape_slat_flow_model_512"], coords)
                        mo = pipe.decode_shape_slat(slat, 512)
                        mesh = mo[0][0] if isinstance(mo, tuple) else mo[0]
                        V, F = mesh_cam(mesh, geo)
                        pred_mesh[mode][part] = (V, F)
                        if len(F):
                            for k, v in fs(surface(V, F, 40000, 2)[0] * 1000, gt[part], TAUS_MM).items():
                                r[f"{k}"] = v
                        if save:
                            import trimesh
                            trimesh.Trimesh(V, F, process=False).export(out / "meshes" / f"{key}__{part}__{mode}__{a.row}.ply")
                    except Exception as e:  # recorded, not fatal
                        r["error"] = repr(e)[:300]
                        print(f"[error] {key} {part} {mode}: {e}", flush=True)
                    r["seconds"] = time.time() - tt
                    rows.append(r)
            if a.offaxis:
                O.clear_pose()
            for mode in (modes if len(parts) == 2 else []):
                if mode == "ss":
                    i = (b0pred & b0gt).sum()
                    rows.append({**base, "part": "soup", "mode": "ss", "b0grid/iou": i / max((b0pred | b0gt).sum(), 1),
                                 "b0grid/precision": i / max(b0pred.sum(), 1), "b0grid/recall": i / max(b0gt.sum(), 1)})
                    continue
                pm = pred_mesh[mode]
                r = {**base, "part": "soup", "mode": mode}
                if len(pm) == 2 and all(len(f) for _, f in pm.values()):
                    (Vh, Fh), (Vo, Fo) = pm["hand"], pm["obj"]
                    V, F = np.r_[Vh, Vo], np.r_[Fh, Fo + len(Vh)]
                    for k, v in fs(surface(V, F, 40000, 2)[0] * 1000, np.r_[gt["hand"], gt["obj"]], TAUS_MM).items():
                        r[k] = v
                rows.append(r)
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(keys)} samples, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    num = [c for c in df.columns if c.startswith(("f@", "chamfer", "ss/", "b0grid/"))]
    print(df.groupby(["part", "mode"])[num].mean().round(3).dropna(axis=1, how="all").to_string(), flush=True)
    print(df.groupby(["part", "mode", "occ_bin"])[[c for c in num if c in ("f@2", "ss/iou", "b0grid/iou")]]
          .mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
