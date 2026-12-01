"""Joint-flow evaluation on the C1 eval frames (spec, "Evaluation"), GPU, from a Pixal3D checkout.

Inputs per frame: the deployed boxes (INSID3 -> prompted head v2, probability 0.3; prep_joint.py), oracle depth (GT
part-centre distances) and oracle matte (the frame's modal hand + object mask), as the C1 rows:
  object   box crop (1.5x pad), Pixal3D stage 1 -> 64^3 -> 32^3 -> stage 2 (512) -> mesh, LoRAs from --lora-ss /
           --lora-512 (C1-box) or the joint checkpoint's stage 1 (--joint)
  hand     HaMeR tokens of the hand box crop (cached), the flow head's final x0_hat -> MANO mesh
Sampling (one loop for both): Pixal3D's stage 1 sampler settings (12 Euler steps, rescale_t 5, CFG 7.5 with rescale
0.7 on t in [0.6, 1]); the hand state takes the same steps from its own noise. Self-conditioning: step k feeds step
k-1's x0_hat of each side through the exchange (zero at the first step), CFG's negative branch has image and hand
features zeroed. Rungs: without --joint the hand head is HaMeR at initialization and the object DiT has no hand input
(rung a: object-only C1-box + pretrained estimator); with --joint the trained model (rung d); --no-exchange zeroes both
exchange paths at test time (ablation).
Rows (rows.parquet; the occlusion bin is joined from the C1 rows at analysis), camera-frame mm, GT surfaces 20K points per part as eval_crop:
  obj  ss          stage 1 IoU / precision / recall in the box crop grid (GT cells from --val-obj, when encoded)
  obj  cascade512  F@1/2/5, Chamfer vs the GT object
  hand mano        F@1/2/5, Chamfer vs the GT hand surface; MPJPE / PA-MPJPE (21 joints) vs DexYCB's hand
  soup cascade512  hand + object meshes vs the GT soup; penetration of the predicted hand into the GT object and into
                   the predicted object (max depth mm, share of hand vertices inside)

    python eval_joint.py --hand-dir /workspace/jh_val --meta meta_val.parquet --obj-geo obj_geo_val.parquet \\
        --keys eval_keys.txt --lora-ss c1box_ss.pt --lora-512 c1box_512.pt [--joint joint.pt] --out out/
"""
import argparse
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
sys.path.insert(0, str(ROOT / "scripts" / "joint"))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0 import geometry as G  # noqa: E402
from sight_of_hand.b0 import lora  # noqa: E402
from encode_b0 import Meshes, full_rgba, surface  # noqa: E402
from eval_b0 import BUCKET, TAUS_MM, build_pipeline, fs, load_sample_raw  # noqa: E402

LAT = "shape_latents/shape_enc_next_dc_f16c32_fp16_{res}_view"


def penetration(hv, V, F):
    """Max depth (mm) and share of the hand vertices inside a mesh: inside by ray parity (trimesh contains), depth =
    distance to the nearest of 60K surface samples. (A nearest-normal sign flags concave regions as inside: it gave
    13 mm for GT hands, which DexYCB's filter holds to <= 2 mm; trimesh's exact signed distance runs out of memory on
    decoded meshes.)"""
    import trimesh
    from scipy.spatial import cKDTree
    if len(F) == 0:
        return np.nan, np.nan
    m = trimesh.Trimesh(V, F, process=False)
    inside = np.asarray(m.contains(hv), bool)
    if not inside.any():
        return 0.0, 0.0
    pts = trimesh.sample.sample_surface(m, 60000, seed=0)[0]
    d = cKDTree(pts).query(hv[inside])[0]
    return float(d.max() * 1000), float(inside.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-dir", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--obj-geo", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--val-obj", help="box-crop object val encoding (GT stage 1 cells)")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--hamer", required=True)
    ap.add_argument("--mano", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--lora-ss", required=True, help="object-only stage 1 LoRA (C1-box); also the base for --joint")
    ap.add_argument("--lora-512", required=True)
    ap.add_argument("--joint", help="joint checkpoint (train_joint.py): stage 1 LoRA + hand linears + hand head")
    ap.add_argument("--no-exchange", action="store_true")
    ap.add_argument("--row", default="joint")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--save-every", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    import torch
    sys.path.insert(0, os.environ.get("PX", "."))
    from sight_of_hand.joint import dit_patch as DP
    from sight_of_hand.joint import exchange as X
    from sight_of_hand.joint import hand as H
    from train_joint import build_hand_flow
    from train_hand import t_grid
    torch.set_grad_enabled(False)
    s3 = boto3.client("s3")
    out = Path(a.out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    keys = sorted(Path(a.keys).read_text().split())
    si, sn = map(int, a.shard.split("/"))
    keys = keys[si::sn]
    meta = pd.read_parquet(a.meta).set_index("key")
    geo_o_tab = pd.read_parquet(a.obj_geo).set_index("key")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx.set_index("key")
    keys = [k for k in keys if k in meta.index and k in geo_o_tab.index and (Path(a.hand_dir) / f"{k}.npz").exists()]
    print(f"{len(keys)} frames in this shard", flush=True)

    a.lora_1024 = None
    pipe = build_pipeline(argparse.Namespace(lora_ss=a.lora_ss, lora_512=a.lora_512, lora_1024=None, rank=a.rank,
                                             alpha=a.alpha))
    fm = pipe.models["sparse_structure_flow_model"]
    dec = pipe.models["sparse_structure_decoder"]
    smp = pipe.sparse_structure_sampler
    sp = pipe.sparse_structure_sampler_params
    DP.add_hand_linears(fm)
    DP.install()
    flow = build_hand_flow(a.hamer, a.stats, a.rank, a.alpha).cuda().eval()
    if a.joint:
        sd = torch.load(a.joint, map_location="cuda")
        hsd = {k[len("hand_flow."):]: v for k, v in sd.items() if k.startswith("hand_flow.")}
        osd = {k: v for k, v in sd.items() if not k.startswith("hand_flow.")}
        lora.load_lora(fm, osd)
        miss, _ = flow.load_state_dict(hsd, strict=False)
        print(f"joint checkpoint: {len(osd)} object tensors, {len(hsd)} hand tensors", flush=True)
    mano = H.ManoR(a.mano, "right").cuda()
    part1h, templ = X.mano_part_onehot(mano.weights), mano.v_template
    faces_t = torch.as_tensor(mano.faces, device="cuda")
    meshes = Meshes(a.data)
    rows, t0, done = [], time.time(), 0
    for sh, ks in idx.loc[keys].reset_index().groupby("shard")["key"].apply(list).to_dict().items():
        raw = load_sample_raw(s3, a.prefix, sh, set(ks))
        for key in ks:
            if key not in raw:
                continue
            z = np.load(io.BytesIO(raw[key]["npz"]))
            _, _, _, (hv_gt, hf_gt), (ov, of_) = meshes.soup(z)
            K = z["K"].astype(np.float64)
            gt = {"hand": surface(hv_gt, hf_gt, 20000, 0)[0] * 1000, "obj": surface(ov, of_, 20000, 1)[0] * 1000}
            row = idx.loc[key]
            base = {"key": key, "grasp_obj": row.grasp_obj, "d": float(row.d), "row": a.row, "box_src": meta.loc[key, "box_src_obj"], "side": meta.loc[key, "side"]}
            geo = C.from_record(geo_o_tab.loc[key].to_dict())
            im = C.crop_image(full_rgba(raw[key]["jpg"], raw[key]["png"]), K, geo).astype(np.float32)
            image = Image.fromarray((im[..., :3] * (im[..., 3:] / 255.0)).astype(np.uint8))
            cam = dict(camera_angle_x=geo["camera_angle_x"], distance=G.D_N, mesh_scale=geo["mesh_scale"])
            cs = pipe.get_proj_cond_ss([image], **cam)
            hz = np.load(Path(a.hand_dir) / f"{key}.npz")
            tt = lambda x: torch.as_tensor(np.asarray(x), device="cuda").float()  # noqa: E731
            tok = tt(hz["tokens"])[None]
            R_h, r_h, L_h = tt(hz["R_h"])[None], tt(hz["r_h"]).view(1), tt(hz["L_h"]).view(1)
            left = torch.tensor([bool(hz["left"])], device="cuda")
            R_o, r_o, L_o = tt(geo["R"])[None], tt(geo["r"]).view(1), tt(geo["L_n"]).view(1)
            f = 256.0 / float(L_h)
            K_h = torch.tensor([[[f, 0, 128.0], [0, f, 128.0], [0, 0, 1.0]]], device="cuda")
            tok_xyz = X.token_centres(R_o, r_o, L_o)
            g = torch.Generator(device="cuda").manual_seed(a.seed)
            x_o = torch.randn(1, fm.in_channels, *[fm.resolution] * 3, device="cuda", generator=g)
            x_h = torch.randn(1, H.STATE_DIM, device="cuda", generator=g)
            prev_hs, prev_o0 = None, None
            exch = bool(a.joint) and not a.no_exchange
            tsec = time.time()
            for t, tp in t_grid(sp["steps"], sp["rescale_t"]):
                hfeat = torch.zeros(1, 16 ** 3, X.C_HAND, device="cuda")
                ofeat = None
                if exch and prev_hs is not None:
                    hv1, _ = H.state_to_mesh(prev_hs, mano, r_h)
                    hvc = H.crop_to_camera(hv1, R_h, left)
                    hfeat = X.hand_token_features(hvc, X.vertex_normals(hvc, faces_t), part1h, templ, tok_xyz)
                    ofeat = X.obj_patch_features(dec(prev_o0.to(next(dec.parameters()).dtype)).float(), R_o, r_o, L_o,
                                                 R_h, left, r_h, K_h)
                pos = DP.with_hand(cs["cond"], hfeat)
                neg = DP.with_hand(cs["neg_cond"], torch.zeros_like(hfeat))
                tm = torch.tensor([1000 * t], device="cuda", dtype=torch.float32)
                dt = next(fm.parameters()).dtype
                v_pos = fm(x_o.to(dt), tm, pos).float()
                if sp["guidance_interval"][0] <= t <= sp["guidance_interval"][1]:
                    v_neg = fm(x_o.to(dt), tm, neg).float()
                    v = sp["guidance_strength"] * v_pos + (1 - sp["guidance_strength"]) * v_neg
                    gr = sp.get("guidance_rescale", 0.0)
                    if gr > 0:
                        x0p, x0c = smp._pred_to_xstart(x_o, t, v_pos), smp._pred_to_xstart(x_o, t, v)
                        x0r = x0c * (x0p.std(dim=list(range(1, x0p.ndim)), keepdim=True)
                                     / x0c.std(dim=list(range(1, x0c.ndim)), keepdim=True))
                        v = smp._xstart_to_pred(x_o, t, gr * x0r + (1 - gr) * x0c)
                else:
                    v = v_pos
                x0_o = smp._pred_to_xstart(x_o, t, v)
                hn, hs = flow.x0(tok, x_h, torch.tensor([t], device="cuda"), ofeat, mano, L_h, r_h)
                v_h = smp._xstart_to_pred(x_h, t, hn)
                x_o = x_o - (t - tp) * v
                x_h = x_h - (t - tp) * v_h
                prev_hs, prev_o0 = hs, x0_o
            t_s1 = time.time() - tsec
            occ = (dec(x_o.to(next(dec.parameters()).dtype)) > 0)
            # hand mesh (camera frame) and metrics
            hv, hj = H.state_to_mesh(prev_hs, mano, r_h)
            hvc = H.crop_to_camera(hv, R_h, left)[0].cpu().numpy().astype(np.float64)
            hjc = H.crop_to_camera(hj, R_h, left)[0].cpu().numpy()
            jg = np.r_[mano.J_regressor.cpu().numpy() @ hv_gt, hv_gt[H.TIPS]]
            rh = {**base, "part": "hand", "mode": "mano", "seconds_s1": t_s1,
                  "mpjpe": float(np.linalg.norm(hjc - jg, axis=-1).mean() * 1000),
                  "pa_mpjpe": float(H.pa_mpjpe(torch.tensor(hjc, dtype=torch.float64)[None],
                                               torch.tensor(jg, dtype=torch.float64)[None])[0] * 1000)}
            Fh = mano.faces
            rh.update(fs(surface(hvc, Fh, 40000, 2)[0] * 1000, gt["hand"], TAUS_MM))
            rows.append(rh)
            # object stage 1 in its crop grid
            ro = {**base, "part": "obj", "mode": "ss"}
            gtp = Path(a.val_obj or "/nonexistent") / LAT.format(res=1024) / key / "view00.npz"
            o64 = occ[0, 0].cpu().numpy()
            if gtp.exists():
                gc = np.zeros((64,) * 3, bool)
                c = np.load(gtp)["coords"].astype(int)
                gc[tuple(c.T)] = True
                i = (o64 & gc).sum()
                ro.update({"ss/iou": i / max((o64 | gc).sum(), 1), "ss/precision": i / max(o64.sum(), 1),
                           "ss/recall": i / max(gc.sum(), 1)})
            ro["ss/n_pred"] = int(o64.sum())
            rows.append(ro)
            # object cascade (stage 2 512 on stage 1's coordinates)
            rc = {**base, "part": "obj", "mode": "cascade512"}
            Vo, Fo = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
            try:
                d32 = torch.nn.functional.max_pool3d(occ.float(), 2, 2, 0) > 0.5
                coords = torch.argwhere(d32)[:, [0, 2, 3, 4]].int()
                rc["n_coords32"] = int(len(coords))
                cl = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [image], coords, **cam)
                torch.manual_seed(a.seed)
                slat = pipe.sample_shape_slat(cl, pipe.models["shape_slat_flow_model_512"], coords)
                mo = pipe.decode_shape_slat(slat, 512)
                mesh = mo[0][0] if isinstance(mo, tuple) else mo[0]
                Vo = C.grid_to_cam(mesh.vertices.float().cpu().numpy(), geo)
                Fo = mesh.faces.long().cpu().numpy()
                if len(Fo):
                    rc.update(fs(surface(Vo, Fo, 40000, 2)[0] * 1000, gt["obj"], TAUS_MM))
            except Exception as e:
                rc["error"] = repr(e)[:300]
                print(f"[error] {key}: {e}", flush=True)
            rows.append(rc)
            rs = {**base, "part": "soup", "mode": "cascade512"}
            if len(Fo):
                V, Fs = np.r_[hvc, Vo], np.r_[Fh, Fo + len(hvc)]
                rs.update(fs(surface(V, Fs, 40000, 2)[0] * 1000, np.r_[gt["hand"], gt["obj"]], TAUS_MM))
                rs["pen_pred_mm"], rs["pen_pred_frac"] = penetration(hvc, Vo, Fo)
            rs["pen_gt_mm"], rs["pen_gt_frac"] = penetration(hvc, ov, of_)
            rs["pen_gtgt_mm"], _ = penetration(hv_gt, ov, of_)
            rows.append(rs)
            if a.save_every and done % a.save_every == 0:
                import trimesh
                trimesh.Trimesh(hvc, Fh, process=False).export(out / "meshes" / f"{key}__hand__{a.row}.ply")
                if len(Fo):
                    trimesh.Trimesh(Vo, Fo, process=False).export(out / "meshes" / f"{key}__obj__{a.row}.ply")
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(keys)}, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    num = [c for c in df.columns if c.startswith(("f@", "chamfer", "ss/", "mpjpe", "pa_mpjpe", "pen_"))]
    print(df.groupby(["part", "mode"])[num].mean().round(3).dropna(axis=1, how="all").to_string(), flush=True)


if __name__ == "__main__":
    main()
