"""Paired Pixal3D evaluation (spec "Paired Pixal3D hand-object flow (stage 1)", section Evaluation plan). GPU, from a
Pixal3D checkout (stage 2's NAF upsampler needs sm90: H100).

Per frame (the C1 / joint-flow eval keys): deployed boxes (prep meta: box_hand, box_obj = v2 for the eval keys),
oracle matte and oracle depth, as the C1-box and joint rows.
  crops    object: the prep's crop record (box crop, pad 1.5); hand: box_crop(box_hand, K, GT hand distance, --hand-pad)
  stage 1  one loop for the pair, Pixal3D's stage 1 sampler settings (12 Euler steps, rescale_t 5, CFG 7.5 with
           rescale 0.7 on t in [0.6, 1]). Each step is ONE forward over [hand, obj, hand_neg, obj_neg] (the
           negative pair only inside the guidance interval): gated adapters by label, exchange live between the
           members of each pair, gate 0 for the negative pair (CFG drops images and exchange together).
  stage 2  per part on stage 1's 32^3 coordinates, with that part's 512 LoRA (--lora-512-hand / --lora-512-obj).
Weights: --pair (train_pair.py checkpoint: both slots + exchange + part embedding), or --lora-ss-hand and
--lora-ss-obj alone = the pair at init (C1 hand + C1-box object, no exchange: the step 1 baseline row).
Ablations: --no-exchange, --no-box-gate, --amodal-dir (per-key channels; without it the amodal gate is 1),
--hard-amodal (gate = 1 where any amodal channel > 0.05, else 0).
Rows (rows.parquet), camera-frame mm, GT surfaces 20K points per part:
  hand|obj  ss          stage 1 IoU / precision / recall vs GT surface cells in the part's crop grid
  hand|obj  cascade512  F@1/2/5, Chamfer vs the part's GT surface
  soup      cascade512  both meshes vs the GT soup; penetration of the predicted hand into the predicted object;
                        cross: share of hand stage 1 cells that land in occupied object cells (double claims)
  timing: seconds_s1 (pair stage 1), seconds_s2 (both stage 2s)

    python eval_pair.py --meta meta_val.parquet --obj-geo obj_geo_val.parquet --keys eval_keys.txt \\
        --pair pair_final_ema0.999.pt --lora-512-hand h512.pt --lora-512-obj o512.pt --out out/
"""
import argparse
import faulthandler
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
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0 import geometry as G  # noqa: E402
from sight_of_hand.b0 import lora  # noqa: E402
from sight_of_hand.joint import boxcrop as BC  # noqa: E402
from sight_of_hand.pair import HAND, OBJ  # noqa: E402
from sight_of_hand.pair import exchange as X  # noqa: E402
from sight_of_hand.pair import gated_lora as GL  # noqa: E402
from sight_of_hand.pair.contact import contact_mask, contact_scores  # noqa: E402
from encode_b0 import Meshes, full_rgba, surface  # noqa: E402
from eval_b0 import BUCKET, TAUS_MM, build_pipeline, fs, load_sample_raw  # noqa: E402


def t_grid(steps=12, rescale_t=5.0):
    s = np.linspace(1, 0, steps + 1)
    s = rescale_t * s / (1 + (rescale_t - 1) * s)
    return list(zip(s[:-1], s[1:]))


def gt_cells(V, F, geo, res=64, n=200000):
    """GT surface occupancy of a part in its crop grid (surface samples -> cells), as Pixal3D's stage 1 target."""
    g = C.cam_to_grid(surface(V, F, n, 3)[0], geo)
    i = np.floor((g + 0.5) * res).astype(int)
    i = i[((i >= 0) & (i < res)).all(1)]
    out = np.zeros((res,) * 3, bool)
    out[tuple(i.T)] = True
    return out


def penetration(hv, V, F):
    """Max depth (mm) and share of hand vertices inside a mesh (ray parity; depth to the nearest of 60K samples)."""
    import trimesh
    from scipy.spatial import cKDTree
    if len(F) == 0 or len(hv) == 0:
        return np.nan, np.nan
    lo, hi = V.min(0), V.max(0)
    near = ((hv >= lo) & (hv <= hi)).all(1)  # only points inside the mesh's bounding box can be inside it
    if not near.any():
        return 0.0, 0.0
    m = trimesh.Trimesh(V, F, process=False)
    inside = np.zeros(len(hv), bool)
    inside[near] = np.asarray(m.contains(hv[near]), bool)
    if not inside.any():
        return 0.0, 0.0
    d = cKDTree(trimesh.sample.sample_surface(m, 60000, seed=0)[0]).query(hv[inside])[0]
    return float(d.max() * 1000), float(inside.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="prep meta_val.parquet: key, box_hand, box_obj, side")
    ap.add_argument("--obj-geo", required=True, help="prep obj_geo_val.parquet (object crop records)")
    ap.add_argument("--keys", required=True)
    ap.add_argument("--hand-pad", type=float, default=1.5)
    ap.add_argument("--pair", help="train_pair.py checkpoint (trainable tensors)")
    ap.add_argument("--lora-ss-hand", help="single-part stage 1 LoRA for the hand slot (without --pair)")
    ap.add_argument("--lora-ss-obj")
    ap.add_argument("--lora-512-hand", required=True)
    ap.add_argument("--lora-512-obj", required=True)
    ap.add_argument("--amodal-dir")
    ap.add_argument("--hard-amodal", action="store_true")
    ap.add_argument("--no-exchange", action="store_true")
    ap.add_argument("--no-box-gate", action="store_true")
    ap.add_argument("--box-dilate", type=float, default=1.1)
    ap.add_argument("--thick-k", type=int, default=0, help="stage 1 trained on k-dilated shells: also score ss vs the "
                    "k-dilated GT cells")
    ap.add_argument("--erode", type=int, default=0, help="erode stage 1 occupancy this many times (3x3x3) before stage 2 "
                    "and the thin-GT ss scores (thick-shell models)")
    ap.add_argument("--joint-probe", help="joint probe checkpoint (scripts/b0/joint_probe.py, warm): right hands get the "
                    "probe's 21 joints from the hand stage 2 latent, an IK-fitted MANO hand, and probe_mano rows")
    ap.add_argument("--probe-only", action="store_true", help="right-hand frames only (where the probe applies)")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--xrank", type=int, default=128)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--row", default="pair")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", help="comma list: K noise samples per frame, batched in stage 1 (rows <row>_s<seed>); seed s alone reproduces --seed s")
    ap.add_argument("--save-pts", type=int, default=0, help="save N hand + 3N object surface samples per sample (out/pts/<key>__<row>.npz, metres)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--save-every", type=int, default=7)
    ap.add_argument("--no-pen", action="store_true", help="skip the predicted-penetration score (trimesh ray parity: "
                    "minutes per frame on large object meshes; the benchmark scorer measures it instead)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    faulthandler.dump_traceback_later(900, repeat=True)  # setup stuck for 15 min (seen on some hosts) dumps stacks
    if not a.pair and not (a.lora_ss_hand and a.lora_ss_obj):
        raise SystemExit("--pair, or both --lora-ss-hand and --lora-ss-obj")
    import boto3
    import torch
    sys.path.insert(0, os.environ.get("PX", "."))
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
    keys = [k for k in keys if k in meta.index and k in geo_o_tab.index and k in idx.index]
    if a.probe_only:
        keys = [k for k in keys if str(meta.loc[k, "side"]) == "right"]
    print(f"{len(keys)} frames in this shard", flush=True)

    pipe = build_pipeline(argparse.Namespace(lora_ss=None, lora_512=a.lora_512_hand, lora_1024=None, rank=a.rank,
                                             alpha=a.alpha))
    sd512 = {"hand": torch.load(a.lora_512_hand, map_location="cuda"),
             "obj": torch.load(a.lora_512_obj, map_location="cuda")}
    fm = pipe.models["sparse_structure_flow_model"]
    dec = pipe.models["sparse_structure_decoder"]
    smp = pipe.sparse_structure_sampler
    sp = pipe.sparse_structure_sampler_params
    GL.inject(fm, a.rank, a.alpha)
    GL.add_part_embedding(fm)
    X.install(fm, every=a.every, rank=a.xrank)
    if a.pair:
        sd = torch.load(a.pair, map_location="cuda")
        own = {k for k in fm.state_dict() if "lora_A" in k or "lora_B" in k or "pair_" in k}
        miss = own - set(sd)
        if miss:
            raise KeyError(f"pair checkpoint lacks {sorted(miss)[:5]}")
        fm.load_state_dict(sd, strict=False)
        print(f"pair checkpoint: {len(sd)} tensors", flush=True)
    else:
        GL.load_slot(fm, torch.load(a.lora_ss_hand, map_location="cuda"), "hand")
        GL.load_slot(fm, torch.load(a.lora_ss_obj, map_location="cuda"), "obj")
        print("pair at init: C1 hand + C1-box object slots, exchange zero", flush=True)
    fm.to("cuda")
    fdt = next(fm.parameters()).dtype
    ddt = next(dec.parameters()).dtype
    meshes = Meshes(a.data)
    probe = None
    if a.joint_probe:
        import torch.nn as nn
        from joint_probe import decode as probe_decode, make_model
        from sight_of_hand.b0.mano_fit import Mano
        from sight_of_hand.pair.mano_ik import dexycb_to_mano_perm, fit_joints
        ck = torch.load(a.joint_probe, map_location="cuda", weights_only=False)
        probe = make_model(torch, nn).cuda().eval()
        probe.load_state_dict(ck["model"])
        p_mu, p_sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
        mano_r = Mano(Path(a.data) / "mano" / "mano_v1_2" / "models", "right").cuda()
    seeds = [int(v) for v in a.seeds.split(",")] if a.seeds else [a.seed]
    nS = len(seeds)
    (out / "pts").mkdir(exist_ok=True)
    labels2 = X.pair_labels(nS, "cuda")
    labels4 = X.pair_labels(2 * nS, "cuda")
    rows, t0, done = [], time.time(), 0
    for sh, ks in idx.loc[keys].reset_index().groupby("shard")["key"].apply(list).to_dict().items():
        raw = load_sample_raw(s3, a.prefix, sh, set(ks))
        for key in ks:
            if key not in raw:
                continue
            faulthandler.dump_traceback_later(600, repeat=True)  # a frame stuck for 10 min dumps every stack
            print(f"[frame] {key}", flush=True)
            z = np.load(io.BytesIO(raw[key]["npz"]))
            _, _, _, (hv_gt, hf_gt), (ov, of_) = meshes.soup(z)
            K = z["K"].astype(np.float64)
            gt = {"hand": surface(hv_gt, hf_gt, 20000, 0)[0] * 1000, "obj": surface(ov, of_, 20000, 1)[0] * 1000}
            cmask = {"hand": contact_mask(gt["hand"], gt["obj"]), "obj": contact_mask(gt["obj"], gt["hand"])}
            row = idx.loc[key]
            m = meta.loc[key]
            base = {"key": key, "grasp_obj": row.grasp_obj, "d": float(row.d), "row": a.row, "side": m["side"],
                    "box_src_hand": m.get("box_src_hand"), "box_src_obj": m.get("box_src_obj")}
            geos = {"obj": C.from_record(geo_o_tab.loc[key].to_dict())}
            gh = BC.box_crop(m["box_hand"], K, BC.part_distance(hv_gt), a.hand_pad, 512)
            gh.update(pad=a.hand_pad, side_mm=float(gh["L_n"] * gh["r"] * 1000))
            geos["hand"] = gh
            rgba = full_rgba(raw[key]["jpg"], raw[key]["png"])
            imgs, cams, conds = {}, {}, {}
            for p in ("hand", "obj"):
                im = C.crop_image(rgba, K, geos[p]).astype(np.float32)
                imgs[p] = Image.fromarray((im[..., :3] * (im[..., 3:] / 255.0)).astype(np.uint8))
                cams[p] = dict(camera_angle_x=geos[p]["camera_angle_x"], distance=G.D_N, mesh_scale=geos[p]["mesh_scale"])
                conds[p] = pipe.get_proj_cond_ss([imgs[p]], **cams[p])
            cat = lambda d1, d2: {k: torch.cat([d1[k], d2[k]]) for k in d1}  # noqa: E731
            pos = cat(conds["hand"]["cond"], conds["obj"]["cond"])
            neg = cat(conds["hand"]["neg_cond"], conds["obj"]["neg_cond"])
            tt = lambda x: torch.as_tensor(np.asarray(x), device="cuda").float()  # noqa: E731
            R = torch.stack([tt(geos["hand"]["R"]), tt(geos["obj"]["R"])])
            rr = torch.stack([tt(geos["hand"]["r"]), tt(geos["obj"]["r"])]).view(2)
            Ln = torch.stack([tt(geos["hand"]["L_n"]), tt(geos["obj"]["L_n"])]).view(2)
            grid, inside = X.pair_grids(R, rr, Ln)
            on = torch.tensor([not a.no_exchange], device="cuda")
            overlap = bool(X.boxes_overlap(tt(m["box_hand"])[None], tt(m["box_obj"])[None], a.box_dilate)[0])
            if not a.no_box_gate:
                on = on & torch.tensor([overlap], device="cuda")
            gate = X.pair_gate(inside, on)
            amodal = None
            if a.amodal_dir and (Path(a.amodal_dir) / f"{key}.npz").exists():
                za = np.load(Path(a.amodal_dir) / f"{key}.npz")
                amodal = torch.stack([tt(za["hand"]) / 255.0, tt(za["obj"]) / 255.0])
                if a.hard_amodal:
                    gate = gate * (amodal.amax(-1) > 0.05).float()
                    amodal = None
            rep = lambda v: None if v is None else torch.cat([v] * nS)  # noqa: E731  (seeds batched: pairs adjacent)
            gridK, gateK, amK = rep(grid), rep(gate), rep(amodal)
            posK, negK = {k: rep(pos[k]) for k in pos}, {k: rep(neg[k]) for k in neg}
            gate4 = torch.cat([gateK, torch.zeros_like(gateK)])
            grid4 = torch.cat([gridK, gridK])
            am4 = torch.cat([amK, amK]) if amK is not None else None
            x = torch.cat([torch.randn(2, fm.in_channels, *[fm.resolution] * 3, device="cuda",
                                       generator=torch.Generator(device="cuda").manual_seed(s)) for s in seeds])
            gi = sp["guidance_interval"]
            torch.cuda.synchronize()
            tsec = time.time()
            for t, tp in t_grid(sp["steps"], sp["rescale_t"]):
                guided = gi[0] <= t <= gi[1]
                if guided:
                    GL.set_parts(fm, labels4)
                    X.set_exchange(fm, labels4, grid4, gate4, am4)
                    cc = {k: torch.cat([posK[k], negK[k]]) for k in posK}
                    v4 = fm(torch.cat([x, x]).to(fdt), torch.full((4 * nS,), 1000 * t, device="cuda"), cc).float()
                    v_pos, v_neg = v4[:2 * nS], v4[2 * nS:]
                    v = sp["guidance_strength"] * v_pos + (1 - sp["guidance_strength"]) * v_neg
                    gr = sp.get("guidance_rescale", 0.0)
                    if gr > 0:
                        dims = list(range(1, x.ndim))
                        x0p, x0c = smp._pred_to_xstart(x, t, v_pos), smp._pred_to_xstart(x, t, v)
                        x0r = x0c * (x0p.std(dim=dims, keepdim=True) / x0c.std(dim=dims, keepdim=True))
                        v = smp._xstart_to_pred(x, t, gr * x0r + (1 - gr) * x0c)
                else:
                    GL.set_parts(fm, labels2)
                    X.set_exchange(fm, labels2, gridK, gateK, amK)
                    v = fm(x.to(fdt), torch.full((2 * nS,), 1000 * t, device="cuda"), posK).float()
                x = x - (t - tp) * v
            torch.cuda.synchronize()
            t_s1 = time.time() - tsec
            occ = (dec(x.to(ddt)) > 0)
            occ_all, base0 = occ, base
            for j, seed in enumerate(seeds):
                row_name = a.row if len(seeds) == 1 else f"{a.row}_s{seed}"
                base = {**base0, "row": row_name, "seed": seed}
                occ = occ_all[2 * j:2 * j + 2]
                occ_raw = occ
                for _ in range(a.erode):
                    occ = ~(torch.nn.functional.max_pool3d((~occ).float(), 3, 1, 1) > 0)
                meshes_pred, n32 = {}, {}
                hand_slat = None
                tsec = time.time()
                for i, p in enumerate(("hand", "obj")):
                    gv, gf = (hv_gt, hf_gt) if p == "hand" else (ov, of_)
                    o64 = occ[i, 0].cpu().numpy()
                    gc = gt_cells(gv, gf, geos[p])
                    inter = (o64 & gc).sum()
                    extra = {}
                    if a.thick_k:
                        gk = torch.from_numpy(gc)[None, None].float()
                        for _ in range(a.thick_k):
                            gk = torch.nn.functional.max_pool3d(gk, 3, 1, 1)
                        gk = gk[0, 0].numpy() > 0
                        orw = occ_raw[i, 0].cpu().numpy()
                        ik = (orw & gk).sum()
                        extra = {"thick/iou": ik / max((orw | gk).sum(), 1), "thick/precision": ik / max(orw.sum(), 1),
                                 "thick/recall": ik / max(gk.sum(), 1), "thick/thin_recall": (orw & gc).sum() / max(gc.sum(), 1),
                                 "thick/n_pred": int(orw.sum())}
                    rows.append({**base, **extra, "part": p, "mode": "ss", "ss/iou": inter / max((o64 | gc).sum(), 1),
                                 "ss/precision": inter / max(o64.sum(), 1), "ss/recall": inter / max(gc.sum(), 1),
                                 "ss/n_pred": int(o64.sum()), "ss/n_gt": int(gc.sum()), "box_overlap": overlap,
                                 "exchange_on": float(gate.amax(1)[i] > 0), "inside_frac": float(gate[i].mean()),
                                 "crop_side_mm": float(geos[p]["side_mm"]), "seconds_s1": t_s1})
                    rc = {**base, "part": p, "mode": "cascade512"}
                    V, Fc = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
                    try:
                        lora.load_lora(pipe.models["shape_slat_flow_model_512"], sd512[p])
                        d32 = torch.nn.functional.max_pool3d(occ[i:i + 1].float(), 2, 2, 0) > 0.5
                        coords = torch.argwhere(d32)[:, [0, 2, 3, 4]].int()
                        rc["n_coords32"] = n32[p] = int(len(coords))
                        cl = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [imgs[p]], coords, **cams[p])
                        torch.manual_seed(seed)
                        slat = pipe.sample_shape_slat(cl, pipe.models["shape_slat_flow_model_512"], coords)
                        if p == "hand":
                            hand_slat = (slat.coords[:, 1:].cpu().numpy().astype(np.int64), slat.feats.float().cpu().numpy())
                        mo = pipe.decode_shape_slat(slat, 512)
                        mesh = mo[0][0] if isinstance(mo, tuple) else mo[0]
                        V = C.grid_to_cam(mesh.vertices.float().cpu().numpy(), geos[p])
                        Fc = mesh.faces.long().cpu().numpy()
                        if len(Fc):
                            ps = surface(V, Fc, 40000, 2)[0] * 1000
                            rc.update(fs(ps, gt[p], TAUS_MM))
                            rc.update(contact_scores(ps, gt[p], cmask[p]))
                    except Exception as e:
                        rc["error"] = repr(e)[:300]
                        print(f"[error] {key} {p}: {e}", flush=True)
                    meshes_pred[p] = (V, Fc)
                    rows.append(rc)
                t_s2 = time.time() - tsec
                tm0 = time.time()
                # cross-part: hand stage 1 cells that land in occupied object cells
                hc = np.argwhere(occ[HAND, 0].cpu().numpy())
                cross = np.nan
                if len(hc):
                    pc = C.grid_to_cam((hc + 0.5) / 64 - 0.5, geos["hand"])
                    go = np.floor((C.cam_to_grid(pc, geos["obj"]) + 0.5) * 64).astype(int)
                    ok = ((go >= 0) & (go < 64)).all(1)
                    oo = occ[OBJ, 0].cpu().numpy()
                    cross = float(oo[tuple(go[ok].T)].sum() / len(hc)) if ok.any() else 0.0
                rs = {**base, "part": "soup", "mode": "cascade512", "cross_cells": cross, "seconds_s1": t_s1,
                      "seconds_s2": t_s2, "box_overlap": overlap}
                (Vh, Fh), (Vo, Fo) = meshes_pred["hand"], meshes_pred["obj"]
                if len(Fh) and len(Fo):
                    V, Fs = np.r_[Vh, Vo], np.r_[Fh, Fo + len(Vh)]
                    rs.update(fs(surface(V, Fs, 40000, 2)[0] * 1000, np.r_[gt["hand"], gt["obj"]], TAUS_MM))
                    if not a.no_pen:
                        hs = surface(Vh, Fh, 1000, 4)[0]
                        rs["pen_pred_mm"], rs["pen_pred_frac"] = penetration(hs, Vo, Fo)
                rs["seconds_metrics"] = time.time() - tm0
                rows.append(rs)
                if probe is not None and hand_slat is not None and str(m["side"]) == "right" and len(hand_slat[0]):
                    try:
                        co, fe = hand_slat
                        x = torch.from_numpy((fe.astype(np.float32) - p_mu) / p_sd)[None].cuda()
                        cc = torch.from_numpy(co.astype(np.float32))[None].cuda()
                        pad = torch.zeros(1, len(co), dtype=torch.bool, device="cuda")
                        with torch.autocast("cuda", torch.bfloat16):
                            _, sc, off = probe(x, cc * 2 + 0.5, pad)
                        Jp = C.grid_to_cam(probe_decode(sc, off, cc, pad, torch)[0].float().cpu().numpy(), geos["hand"])
                        Jg = z["joints"].astype(np.float64)
                        from joint_probe import procrustes
                        rp = {**base, "part": "hand", "mode": "probe_mano",
                              "probe_mpjpe": float(np.linalg.norm(Jp - Jg, axis=1).mean() * 1000),
                              "probe_pa_mpjpe": float(np.linalg.norm(procrustes(Jp, Jg) - Jg, axis=1).mean() * 1000)}
                        perm = dexycb_to_mano_perm(mano_r, hv_gt, Jg)
                        with torch.enable_grad():
                            vf, jf, ik = fit_joints(mano_r, Jp[perm][None], n_starts=16, iters=800)
                        vf = vf[0].astype(np.float64)
                        rp.update({"ik_rms_mm": float(ik[0] * 1000),
                                   "mpjpe": float(np.linalg.norm(jf[0] - Jg[perm], axis=1).mean() * 1000)})
                        ps = surface(vf, mano_r.faces, 40000, 2)[0] * 1000
                        rp.update(fs(ps, gt["hand"], TAUS_MM))
                        rp.update(contact_scores(ps, gt["hand"], cmask["hand"]))
                        rows.append(rp)
                        rq = {**base, "part": "soup", "mode": "probe_mano"}
                        if len(Fo):
                            V, Fs = np.r_[vf, Vo], np.r_[mano_r.faces, Fo + len(vf)]
                            rq.update(fs(surface(V, Fs, 40000, 2)[0] * 1000, np.r_[gt["hand"], gt["obj"]], TAUS_MM))
                            rq["pen_pred_mm"], rq["pen_pred_frac"] = penetration(vf, Vo, Fo)
                        rq["pen_gt_mm"], rq["pen_gt_frac"] = penetration(vf, ov, of_)
                        rows.append(rq)
                        if a.save_every and done % a.save_every == 0:
                            import trimesh
                            trimesh.Trimesh(vf, mano_r.faces, process=False).export(out / "meshes" / f"{key}__handmano__{row_name}.ply")
                    except Exception as e:
                        print(f"[probe error] {key}: {e!r}", flush=True)
                if a.save_every and done % a.save_every == 0:
                    import trimesh
                    for p, (V, Fc) in meshes_pred.items():
                        if len(Fc):
                            trimesh.Trimesh(V, Fc, process=False).export(out / "meshes" / f"{key}__{p}__{row_name}.ply")
                if a.save_pts and len(meshes_pred["hand"][1]) and len(meshes_pred["obj"][1]):
                    (Vh, Fh), (Vo, Fo) = meshes_pred["hand"], meshes_pred["obj"]
                    np.savez_compressed(out / "pts" / f"{key}__{row_name}.npz",
                                        hand=surface(Vh, Fh, a.save_pts, 5)[0].astype(np.float32),
                                        obj=surface(Vo, Fo, 3 * a.save_pts, 6)[0].astype(np.float32))
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(keys)}, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    faulthandler.cancel_dump_traceback_later()
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    num = [c for c in df.columns if c.startswith(("f@", "chamfer", "contact/", "ss/", "thick/", "pen_", "cross", "seconds", "probe_",
                                                   "mpjpe", "ik_"))]
    print(df.groupby(["part", "mode"])[num].mean().round(3).dropna(axis=1, how="all").to_string(), flush=True)


if __name__ == "__main__":
    main()
