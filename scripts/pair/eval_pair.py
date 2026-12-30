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
import math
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
from sight_of_hand.pair import img_xattn as IX  # noqa: E402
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


def with_depth(geo, r):
    """The same crop (axis, extent) at another depth r: the cube slides along its ray."""
    g = dict(geo)
    g["r"] = float(r)
    g["centre"] = np.asarray(geo["centre"], np.float64) / np.linalg.norm(geo["centre"]) * r
    g["side_mm"] = float(g["L_n"] * r * 1000.0)
    return g


def sample_free(fm, smp, sp, conds, labels, seed, noise=None):
    """Stage 1 samples with the exchange off, one per (cond, part label) pair, batched: label -1 = stock Pixal3D (both
    adapters and the part embedding off), 0 / 1 = the hand / object slot. Same sampler, CFG and rescale as the paired
    loop; sample i starts from the noise of seed `seed` (as the paired loop's first pair)."""
    import torch
    fdt = next(fm.parameters()).dtype
    lab = torch.tensor(labels, device="cuda")
    n = len(labels)
    X.set_exchange(fm, lab, None, None, enabled=False)
    IX.set_imgx(fm, None)  # first passes (and the rho head's inputs) stay as trained: image attention only when paired
    pos = {k: torch.cat([c["cond"][k] for c in conds]) for k in conds[0]["cond"]}
    neg = {k: torch.cat([c["neg_cond"][k] for c in conds]) for k in conds[0]["neg_cond"]}
    x = noise if noise is not None else torch.cat([torch.randn(1, fm.in_channels, *[fm.resolution] * 3, device="cuda",
                               generator=torch.Generator(device="cuda").manual_seed(seed)) for _ in range(n)])
    gi = sp["guidance_interval"]
    for t, tp in t_grid(sp["steps"], sp["rescale_t"]):
        GL.set_parts(fm, lab)
        if gi[0] <= t <= gi[1]:
            cc = {k: torch.cat([pos[k], neg[k]]) for k in pos}
            v2 = fm(torch.cat([x, x]).to(fdt), torch.full((2 * n,), 1000 * t, device="cuda"), cc).float()
            v_pos, v_neg = v2[:n], v2[n:]
            v = sp["guidance_strength"] * v_pos + (1 - sp["guidance_strength"]) * v_neg
            gr = sp.get("guidance_rescale", 0.0)
            if gr > 0:
                dims = list(range(1, x.ndim))
                x0p, x0c = smp._pred_to_xstart(x, t, v_pos), smp._pred_to_xstart(x, t, v)
                x0r = x0c * (x0p.std(dim=dims, keepdim=True) / x0c.std(dim=dims, keepdim=True))
                v = smp._xstart_to_pred(x, t, gr * x0r + (1 - gr) * x0c)
        else:
            v = fm(x.to(fdt), torch.full((n,), 1000 * t, device="cuda"), pos).float()
        x = x - (t - tp) * v
    return x


def stock_ss(fm, smp, sp, cond, seed):
    return sample_free(fm, smp, sp, [cond], [-1], seed)


def front_by_ray(occ, geo, K, shape, bin_px):
    """Occupied cells -> {image ray bin: nearest cell distance} (camera-frame metres at the crop's r), with the bin's
    image pixel (for the label lookup). Bins are bin_px image pixels square."""
    c = np.argwhere(occ)
    if not len(c):
        return pd.DataFrame(columns=["bin", "d", "u", "v"])
    p = C.grid_to_cam((c + 0.5) / occ.shape[0] - 0.5, geo)
    uv = p @ K.T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    H, W = shape
    ok = (p[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    nb = int(np.ceil(W / bin_px))
    df = pd.DataFrame({"bin": (v[ok] // bin_px).astype(int) * nb + (u[ok] // bin_px).astype(int),
                       "d": np.linalg.norm(p[ok], axis=1), "u": u[ok], "v": v[ok]})
    return df.loc[df.groupby("bin").d.idxmin()].set_index("bin")


def register_rho(occ_u, geo_u, occ_h, geo_h, occ_o, geo_o, K, lab):
    """Scale-register each part's stage 1 front surface to the stock union's, per shared image ray. A part crop at a
    wrong depth is the true geometry scaled about the camera centre, so along a ray the union / part front distance
    ratio is that part's scale: s = median over the rays the part's label covers. rho = (r_o s_o) / (r_h s_h) (the
    union's own scale cancels)."""
    bin_px = max(1.0, geo_u["L_n"] * K[0, 0] / occ_u.shape[0])  # one union cell in image pixels
    fu = front_by_ray(occ_u, geo_u, K, lab.shape, bin_px)
    out = {"bin_px": bin_px, "rho_reg": np.nan}
    if not len(fu):
        return out
    fu["lab"] = lab[fu.v.astype(int), fu.u.astype(int)]
    s = {}
    for name, o, g, k in (("hand", occ_h, geo_h, 1), ("obj", occ_o, geo_o, 2)):
        fp = front_by_ray(o, g, K, lab.shape, bin_px)
        fp = fp[lab[fp.v.astype(int), fp.u.astype(int)] == k] if len(fp) else fp
        j = fu[fu.lab == k].join(fp[["d"]], rsuffix="_p", how="inner")
        out[f"n_rays_{name}"] = int(len(j))
        if len(j) >= 5:
            ratio = j.d / j.d_p
            s[name] = float(np.median(ratio))
            out[f"scale_spread_{name}"] = float(ratio.quantile(0.75) / ratio.quantile(0.25))
    if len(s) == 2:
        out["rho_reg"] = (geo_o["r"] * s["obj"]) / (geo_h["r"] * s["hand"])
    return out


def sensor_rho(depth, occ_h, geo_h, occ_o, geo_o, K, lab):
    """register_rho with a depth sensor in place of the stock union pass: per image ray bin (one hand-crop cell), the
    sensor's distance (median of the bin's valid pixels, back-projected) over the part's predicted front distance is
    that part's scale; s = median over the part's labelled rays; rho = (r_o s_o) / (r_h s_h). depth: metres, aligned to
    the RGB frame (0 = no return)."""
    bin_px = max(2.0, geo_h["L_n"] * K[0, 0] / occ_h.shape[0])
    H, W = lab.shape
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    d = z * np.sqrt(((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2 + 1)
    nb = int(np.ceil(W / bin_px))
    fs_ = pd.DataFrame({"bin": (v // bin_px).astype(int) * nb + (u // bin_px).astype(int), "d": d})
    fs_ = fs_.groupby("bin").d.median().to_frame()
    out = {"bin_px": bin_px, "rho_sensor": np.nan}
    for name, k in (("hand", 1), ("obj", 2)):
        out[f"hole_{name}"] = float((depth[lab == k] <= 0).mean()) if (lab == k).any() else np.nan
    s = {}
    for name, o, g, k in (("hand", occ_h, geo_h, 1), ("obj", occ_o, geo_o, 2)):
        fp = front_by_ray(o, g, K, lab.shape, bin_px)
        fp = fp[lab[fp.v.astype(int), fp.u.astype(int)] == k] if len(fp) else fp
        j = fs_.join(fp[["d"]], rsuffix="_p", how="inner")
        out[f"n_rays_{name}"] = int(len(j))
        if len(j) >= 5:
            ratio = j.d / j.d_p
            s[name] = float(np.median(ratio))
            out[f"scale_spread_{name}"] = float(ratio.quantile(0.75) / ratio.quantile(0.25))
    if len(s) == 2:
        out["rho_sensor"] = (geo_o["r"] * s["obj"]) / (geo_h["r"] * s["hand"])
    return out


def union_rho(occ, geo_u, K, lab, gap=1.5):
    """Stock union-crop occupancy (64^3 bool) -> depth ratio estimates, scale-free (the union crop's own r cancels).
    Cells are grouped by the crop ray they sit on (64 x 64 bins of the crop image); along each ray only the first
    contiguous run of occupied cells is kept (a gap over `gap` cell sides ends it), so what lies behind the front
    part (the object behind the hand) is dropped. Kept cells take the label map value (1 hand, 2 object) at their
    projection. rho_aabb: |AABB centre(object cells)| / |AABB centre(hand cells)|, AABB over the 2nd-98th percentiles
    (primary, the estimator of part_distance's ratio). rho_front: ratio of the median front-cell depth."""
    c = np.argwhere(occ)
    out = {"n_cells": int(len(c)), "n_hand_cells": 0, "n_obj_cells": 0, "rho_aabb": np.nan, "rho_front": np.nan}
    if not len(c):
        return out
    n = occ.shape[0]
    p = C.grid_to_cam((c + 0.5) / n - 0.5, geo_u)
    d = np.linalg.norm(p, axis=1)
    uvc = C.project(p, geo_u) / (geo_u["N"] / n)
    ray = np.floor(uvc[:, 1]).astype(int) * n + np.floor(uvc[:, 0]).astype(int)
    cell = geo_u["side_mm"] / 1000.0 / n
    o = np.lexsort((d, ray))
    keep = np.zeros(len(p), bool)
    first = np.zeros(len(p), bool)
    prev_ray, prev_d, run = None, None, True
    for k in o:
        if ray[k] != prev_ray:
            prev_ray, run = ray[k], True
            first[k] = True
        elif d[k] - prev_d > gap * cell:
            run = False
        keep[k] = run
        prev_d = d[k]
    uv = p @ K.T
    u, v = np.rint(uv[:, 0] / uv[:, 2]).astype(int), np.rint(uv[:, 1] / uv[:, 2]).astype(int)
    H, W = lab.shape
    ok = (p[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    L = np.zeros(len(p), int)
    L[ok] = lab[v[ok], u[ok]]
    # the label of a ray = its front cell's label; the run behind it inherits it
    rl = pd.Series(L[first], index=ray[first])
    L = np.where(keep, rl.reindex(ray).fillna(0).astype(int).values, 0)
    fr = {}
    for k, name in ((1, "hand"), (2, "obj")):
        q = p[L == k]
        out[f"n_{name}_cells"] = int(len(q))
        if len(q):
            lo, hi = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
            out[f"r_{name}_aabb"] = float(np.linalg.norm((lo + hi) / 2))
            fr[name] = float(np.median(d[first & (L == k)])) if (first & (L == k)).any() else np.nan
    if out["n_hand_cells"] and out["n_obj_cells"]:
        out["rho_aabb"] = out["r_obj_aabb"] / out["r_hand_aabb"]
        out["rho_front"] = fr["obj"] / fr["hand"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="prep meta_val.parquet: key, box_hand, box_obj, side")
    ap.add_argument("--obj-geo", help="prep obj_geo_val.parquet (object crop records); without it, the object crop is "
                    "box_crop(meta box_obj, oracle depth, --obj-pad), as the hand's")
    ap.add_argument("--obj-pad", type=float, default=1.5)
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
    ap.add_argument("--img-xattn", action="store_true", help="the checkpoint has image cross-attention (train_pair)")
    ap.add_argument("--imgx-every", type=int, default=4)
    ap.add_argument("--imgx-dim", type=int, default=256)
    ap.add_argument("--imgx-heads", type=int, default=8)
    ap.add_argument("--imgx-ctx", type=int, default=0)
    ap.add_argument("--no-box-gate", action="store_true")
    ap.add_argument("--box-dilate", type=float, default=1.1)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--xrank", type=int, default=128)
    ap.add_argument("--first-k", type=int, default=1, help="consensus first pass (--obj-depth learned): K stage 1 "
                    "samples per part, 50%% voxel vote, re-encoded (stage 1 encoder) as the head's and stage 1.2's input")
    ap.add_argument("--rho-avg", action="store_true", help="with --first-k K: use the geometric mean of the head's "
                    "estimates on the K seeds as rho")
    ap.add_argument("--rho-only", action="store_true", help="registration rows only: skip the refinement pass and "
                    "stage 2 (no meshes)")
    ap.add_argument("--loop-rounds", type=int, default=1, help="--obj-depth learned with --pair-refine: rounds of "
                    "(stage 1.2 pass at rho -> stage 2) with the registration head re-run on each round's refined latents "
                    "to give the next round's rho; rows <row>_r<i>, one per round")
    ap.add_argument("--ghost-sigma", type=float, default=0.0, help="stage 1.2 checkpoint trained with --ghost-sigma: "
                    "temperature T on the head's sigma; the first pass's object occupancy is blurred over log-depth sd "
                    "clamp(T sigma, --ghost-min, --ghost-max) about its learned crop depth")
    ap.add_argument("--ghost-min", type=float, default=0.005)
    ap.add_argument("--ghost-max", type=float, default=0.05)
    ap.add_argument("--pair-refine", help="stage 1.2 (grounding) checkpoint (train_pair --estimate): the exchange pass "
                    "uses these LoRAs, conditioned on the first pass's latents; --pair is the first pass")
    ap.add_argument("--bridge-window", type=int, default=0, help="the pair checkpoint's cross-attention bridge window")
    ap.add_argument("--bridge-dim", type=int, default=128)
    ap.add_argument("--bridge-heads", type=int, default=4)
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
    ap.add_argument("--image-dir", help="replacement RGB frames <dir>/<key>.jpg (same camera and size, e.g. the Cycles "
                    "twins of scripts/m2/twin_dexycb.py); the label matte, geometry and boxes stay DexYCB's")
    ap.add_argument("--obj-depth", default="gt", choices=["gt", "hand", "union", "register", "learned", "sensor"],
                    help="object crop depth r_obj: gt (oracle part distance), hand (r_obj = r_hand), union (r_obj = rho "
                    "* r_hand, rho from one stock-Pixal3D stage 1 pass on the union crop of both boxes, adapters off; "
                    "test-time depth resolution), register (one batched stage 1 call: stock on the union crop + the hand "
                    "and object slots on their crops, exchange off; each part's front surface is scale-registered to "
                    "the union's along shared rays). The hand keeps its oracle depth.")
    ap.add_argument("--union-pad", type=float, default=1.5)
    ap.add_argument("--sensor-dir", help="--obj-depth sensor: <dir>/<key>.png, uint16 depth in mm aligned to the RGB "
                    "frame (0 = no return); the first pass (both slots at the hand depth) is scale-registered to it "
                    "along shared rays (sensor_rho)")
    ap.add_argument("--rho-head", help="--obj-depth learned: scripts/rho/train_rho.py checkpoint (rho_head.pt). Both "
                    "slots run stage 1 with the exchange off (r-free latents), the head reads them and the crops' "
                    "records, r_obj = exp(mu) * r_hand")
    ap.add_argument("--hand-from", help="--obj-depth learned: a dir of <key>.npz with hand_v_cam (778,3), a predicted MANO "
                    "hand in the image camera (sight-of-hand-eval hort/dump.py: WiLoR). It replaces the generated hand: "
                    "moved along its ray to the hand crop's depth, voxelized and encoded into the hand slot's stage 1 "
                    "latent for the registration head, and output as the hand mesh (also as <out>/fits/<key>__hand__"
                    "<row>_mano.ply, so no MANO fit is needed)")
    ap.add_argument("--hand-mirror-gt", help="--hand-from: gt.npz with keys + mirror (M3 held-out): mirrored frames' hands "
                    "were predicted on the mirrored image, so x -> -x back to the original camera")
    ap.add_argument("--rho-head-extra", help="--obj-depth learned: a second head scored on the same first-pass latents "
                    "(rows: rho_extra); not used for placement")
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
    geo_o_tab = pd.read_parquet(a.obj_geo).set_index("key") if a.obj_geo else None
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx.set_index("key")
    keys = [k for k in keys if k in meta.index and (geo_o_tab is None or k in geo_o_tab.index) and k in idx.index]
    if a.image_dir:
        keys = [k for k in keys if (Path(a.image_dir) / f"{k}.jpg").exists()]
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
    X.install(fm, every=a.every, rank=a.xrank, window=a.bridge_window, attn_dim=a.bridge_dim, attn_heads=a.bridge_heads)
    if a.img_xattn:
        print(f"image cross-attention blocks {IX.install(fm, every=a.imgx_every, d=a.imgx_dim, heads=a.imgx_heads, ctx=a.imgx_ctx or None)}",
              flush=True)
    if a.pair:
        sd = torch.load(a.pair, map_location="cuda")
        own = {k for k in fm.state_dict() if "lora_A" in k or "lora_B" in k or "pair_" in k}
        miss = {k for k in own - set(sd) if ".attn." not in k}  # a bridge the checkpoint lacks stays zero (inert)
        if miss:
            raise KeyError(f"pair checkpoint lacks {sorted(miss)[:5]}")
        fm.load_state_dict(sd, strict=False)
        print(f"pair checkpoint: {len(sd)} tensors ({len(own - set(sd))} zero-init bridge tensors not in it)", flush=True)
    else:
        GL.load_slot(fm, torch.load(a.lora_ss_hand, map_location="cuda"), "hand")
        GL.load_slot(fm, torch.load(a.lora_ss_obj, map_location="cuda"), "obj")
        print("pair at init: C1 hand + C1-box object slots, exchange zero", flush=True)
    sd_first = sd_refine = None
    if a.pair_refine:
        X.install_estimate(fm, ghost=a.ghost_sigma > 0)
        own = {k for k in fm.state_dict() if "lora_A" in k or "lora_B" in k or "pair_" in k}
        sd_refine = {k: v.cuda() for k, v in torch.load(a.pair_refine, map_location="cuda").items() if k in own}
        if own - set(sd_refine):
            raise KeyError(f"refine checkpoint lacks {sorted(own - set(sd_refine))[:5]}")
        sd_first = {k: v.detach().clone() for k, v in fm.state_dict().items() if k in own}  # first pass: --pair
        print(f"stage 1.2 checkpoint: {len(sd_refine)} tensors", flush=True)
    fm.to("cuda")
    rho_head, rho_extra = None, None
    if a.obj_depth == "learned":
        from sight_of_hand.pair.rho_head import build_head

        def load_head(path):
            ck = torch.load(path, map_location="cuda", weights_only=False)
            h = build_head(ck["args"]).cuda().eval()
            h.load_state_dict(ck["model"])
            h.eval_args = ck["args"]
            print(f"rho head {path}: arch {ck['args'].get('arch', 'v1')}, val {ck.get('val')}", flush=True)
            return h

        rho_head = load_head(a.rho_head)
        rho_extra = load_head(a.rho_head_extra) if a.rho_head_extra else None
    fdt = next(fm.parameters()).dtype
    ddt = next(dec.parameters()).dtype
    ss_enc, dec_res = None, (64, 64, 64)
    wmir = {}
    if a.hand_from:
        if a.obj_depth != "learned":
            raise SystemExit("--hand-from needs --obj-depth learned")
        (out / "fits").mkdir(parents=True, exist_ok=True)
        if a.hand_mirror_gt:
            zg = np.load(a.hand_mirror_gt)
            wmir = {str(k): int(v) for k, v in zip(zg["keys"], zg["mirror"])}
    if a.first_k > 1 or a.hand_from:
        from sight_of_hand.pair.ss_decoder import SSEncoder
        ss_enc = SSEncoder.load("/workspace/ss_enc.safetensors").to("cuda").eval()
    meshes = Meshes(a.data)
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
            if geo_o_tab is not None:
                geos = {"obj": C.from_record(geo_o_tab.loc[key].to_dict())}
            else:
                go = BC.box_crop(m["box_obj"], K, BC.part_distance(ov), a.obj_pad, 512)
                go.update(pad=a.obj_pad, side_mm=float(go["L_n"] * go["r"] * 1000))
                geos = {"obj": go}
            gh = BC.box_crop(m["box_hand"], K, BC.part_distance(hv_gt), a.hand_pad, 512)
            gh.update(pad=a.hand_pad, side_mm=float(gh["L_n"] * gh["r"] * 1000))
            geos["hand"] = gh
            jpg = (Path(a.image_dir) / f"{key}.jpg").read_bytes() if a.image_dir else raw[key]["jpg"]
            rgba = full_rgba(jpg, raw[key]["png"])
            xl = None  # the first pass's latents (--obj-depth learned), for --refine-t0
            wilor = None
            if a.obj_depth != "gt":
                r_h, r_o = gh["r"], BC.part_distance(ov)
                rr_ = {**base, "part": "rho", "mode": a.obj_depth, "rho_gt": r_o / r_h, "r_hand": r_h}
                rho = 1.0
                if a.obj_depth == "union":
                    tsec = time.time()
                    bh, bo = np.asarray(m["box_hand"], float), np.asarray(m["box_obj"], float)
                    ub = (min(bh[0], bo[0]), min(bh[1], bo[1]), max(bh[2], bo[2]), max(bh[3], bo[3]))
                    gu = BC.box_crop(ub, K, r_h, a.union_pad, 512)
                    imu = C.crop_image(rgba, K, gu).astype(np.float32)
                    imu = Image.fromarray((imu[..., :3] * (imu[..., 3:] / 255.0)).astype(np.uint8))
                    cu = pipe.get_proj_cond_ss([imu], camera_angle_x=gu["camera_angle_x"], distance=G.D_N,
                                               mesh_scale=gu["mesh_scale"])
                    xu = stock_ss(fm, smp, sp, cu, a.seed)
                    occu = (dec(xu.to(ddt)) > 0)[0, 0].cpu().numpy()
                    lab = np.asarray(Image.open(io.BytesIO(raw[key]["png"])))
                    est = union_rho(occu, gu, K, lab)
                    rr_.update(est, seconds_union=time.time() - tsec, union_side_mm=float(gu["side_mm"]))
                    rho = est["rho_aabb"] if np.isfinite(est["rho_aabb"]) else 1.0
                    rr_["fallback"] = not np.isfinite(est["rho_aabb"])
                if a.obj_depth == "register":
                    tsec = time.time()
                    bh, bo = np.asarray(m["box_hand"], float), np.asarray(m["box_obj"], float)
                    ub = (min(bh[0], bo[0]), min(bh[1], bo[1]), max(bh[2], bo[2]), max(bh[3], bo[3]))
                    gu = BC.box_crop(ub, K, r_h, a.union_pad, 512)
                    go0 = with_depth(geos["obj"], r_h)  # any depth: without the exchange the slot output is r-free
                    cs = []
                    for g in (gu, gh, go0):
                        im_ = C.crop_image(rgba, K, g).astype(np.float32)
                        im_ = Image.fromarray((im_[..., :3] * (im_[..., 3:] / 255.0)).astype(np.uint8))
                        cs.append(pipe.get_proj_cond_ss([im_], camera_angle_x=g["camera_angle_x"], distance=G.D_N,
                                                        mesh_scale=g["mesh_scale"]))
                    xr = sample_free(fm, smp, sp, cs, [-1, HAND, OBJ], a.seed)
                    oc = (dec(xr.to(ddt)) > 0)[:, 0].cpu().numpy()
                    lab = np.asarray(Image.open(io.BytesIO(raw[key]["png"])))
                    est = register_rho(oc[0], gu, oc[1], gh, oc[2], go0, K, lab)
                    rr_.update(est, seconds_register=time.time() - tsec)
                    rho = est["rho_reg"] if np.isfinite(est["rho_reg"]) else 1.0
                    rr_["fallback"] = not np.isfinite(est["rho_reg"])
                if a.obj_depth == "sensor":
                    tsec = time.time()
                    go0 = with_depth(geos["obj"], r_h)  # any depth: without the exchange the slot output is r-free
                    cs = []
                    for g in (gh, go0):
                        im_ = C.crop_image(rgba, K, g).astype(np.float32)
                        im_ = Image.fromarray((im_[..., :3] * (im_[..., 3:] / 255.0)).astype(np.uint8))
                        cs.append(pipe.get_proj_cond_ss([im_], camera_angle_x=g["camera_angle_x"], distance=G.D_N,
                                                        mesh_scale=g["mesh_scale"]))
                    if sd_first is not None:
                        fm.load_state_dict(sd_first, strict=False)
                        X.set_estimate(fm, None)
                    xs = sample_free(fm, smp, sp, cs, [HAND, OBJ], a.seed)
                    oc = (dec(xs.to(ddt)) > 0)[:, 0].cpu().numpy()
                    lab = np.asarray(Image.open(io.BytesIO(raw[key]["png"])))
                    dep = np.asarray(Image.open(Path(a.sensor_dir) / f"{key}.png")).astype(np.float64) / 1000.0
                    est = sensor_rho(dep, oc[0], gh, oc[1], go0, K, lab)
                    rr_.update(est, seconds_sensor=time.time() - tsec)
                    rho = est["rho_sensor"] if np.isfinite(est["rho_sensor"]) else 1.0
                    rr_["fallback"] = not np.isfinite(est["rho_sensor"])
                if a.obj_depth == "learned":
                    tsec = time.time()
                    go0 = with_depth(geos["obj"], r_h)
                    cs = []
                    for g in (gh, go0):
                        im_ = C.crop_image(rgba, K, g).astype(np.float32)
                        im_ = Image.fromarray((im_[..., :3] * (im_[..., 3:] / 255.0)).astype(np.uint8))
                        cs.append(pipe.get_proj_cond_ss([im_], camera_angle_x=g["camera_angle_x"], distance=G.D_N,
                                                        mesh_scale=g["mesh_scale"]))
                    if sd_first is not None:
                        fm.load_state_dict(sd_first, strict=False)
                        X.set_estimate(fm, None)
                    if a.first_k > 1:  # consensus first pass: K samples per part, 50% voxel vote, re-encoded
                        nz = torch.cat([torch.randn(2, fm.in_channels, *[fm.resolution] * 3, device="cuda",
                                                    generator=torch.Generator(device="cuda").manual_seed(a.seed + q))
                                        for q in range(a.first_k)])
                        xk = sample_free(fm, smp, sp, cs * a.first_k, [HAND, OBJ] * a.first_k, a.seed, noise=nz)
                        occ = (dec(xk.to(ddt)) > 0)[:, 0].float().view(a.first_k, 2, *dec_res).sum(0)
                        vote = occ >= math.ceil(a.first_k / 2)  # (2, 64, 64, 64): hand, object
                        with torch.no_grad():
                            xl = ss_enc(vote.float()).float()
                    else:
                        xl = sample_free(fm, smp, sp, cs, [HAND, OBJ], a.seed).float()
                    if a.hand_from:  # the predicted (WiLoR) hand replaces the generated one in the hand slot
                        Wv = np.load(Path(a.hand_from) / f"{key}.npz")["hand_v_cam"].astype(np.float64)
                        if wmir.get(key, 0):
                            Wv[:, 0] *= -1.0
                        c_ = (Wv.min(0) + Wv.max(0)) / 2
                        dW = float(np.linalg.norm(c_))
                        Wv = Wv + c_ / dW * (r_h - dW)
                        wilor = (Wv, hf_gt)
                        with torch.no_grad():
                            occw = torch.as_tensor(gt_cells(Wv, hf_gt, gh), device="cuda")[None]
                            xl = torch.cat([ss_enc(occw.float()).float(), xl[1:2]])
                        rr_.update(wilor_depth_err_mm=(dW - r_h) * 1000.0)
                    tt_ = lambda v: torch.as_tensor(np.asarray(v), device="cuda").float()[None]  # noqa: E731
                    geo_args = (tt_(gh["R"]), tt_(gh["L_n"]).view(1), tt_(go0["R"]), tt_(go0["L_n"]).view(1))
                    geo_args_loop = geo_args
                    pts = None

                    def run_head(h):
                        nonlocal pts
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            if hasattr(h, "pts_in"):  # v5: the first-pass latents decoded to surface points
                                if pts is None:
                                    from sight_of_hand.pair.ss_decoder import surface_points
                                    lg = dec(xl.to(ddt)).float()[:, 0]
                                    ph, pn, pv = surface_points(lg, h.eval_args.get("n_pts", 4096),
                                                                torch.Generator(device="cuda").manual_seed(0))
                                    pts = (ph[0:1], pn[0:1], pv[0:1], ph[1:2], pn[1:2], pv[1:2])
                                o = h(xl[0:1], xl[1:2], geo_args[0], geo_args[1], geo_args[2], geo_args[3], pts=pts,
                                      loops=h.eval_args.get("loops_eval", 2), return_all=True)
                                return o["mu"], o["ls"]
                            return h(xl[0:1], xl[1:2], *geo_args)

                    mu, ls = run_head(rho_head)
                    rho = float(torch.exp(mu)[0])
                    rr_.update(rho_learned=rho, log_sigma=float(ls[0]), seconds_learned=time.time() - tsec,
                               lat_mean=float(xl.mean()), lat_std=float(xl.std()))
                    if a.first_k > 1 and rho_head is not None and not hasattr(rho_head, "pts_in"):
                        # the head on each consensus seed alone: seed spread as a per-frame confidence
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            for q in range(a.first_k):
                                mq, lq = rho_head(xk[2 * q:2 * q + 1].float(), xk[2 * q + 1:2 * q + 2].float(), *geo_args)
                                rr_.update({f"rho_seed{q}": float(torch.exp(mq)[0]), f"log_sigma_seed{q}": float(lq[0])})
                        ls_seeds = [math.log(rr_[f"rho_seed{q}"]) for q in range(a.first_k)]
                        rr_["rho_seed_spread"] = float(np.std(ls_seeds))
                        if a.rho_avg:  # the geometric mean over the seeds replaces the head's estimate on the vote
                            rho = float(math.exp(np.mean(ls_seeds)))
                    if rho_extra is not None:
                        mu2, ls2 = run_head(rho_extra)
                        rr_.update(rho_extra=float(torch.exp(mu2)[0]), log_sigma_extra=float(ls2[0]))
                rr_["rho_used"] = rho
                rows.append(rr_)
                rr_last = rr_
                print(f"[rho] gt {r_o / r_h:.3f} used {rho:.3f}", flush=True)
                geos["obj"] = with_depth(geos["obj"], rho * r_h)
            loop_geo = None  # --loop-rounds: geometry args of the head, set in the learned branch
            for rnd in range(0 if a.rho_only else a.loop_rounds):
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
                IX.set_imgx(fm, IX.patch_rays(R, Ln) if a.img_xattn else None)  # depth-free: the same at any depth
                x = torch.cat([torch.randn(2, fm.in_channels, *[fm.resolution] * 3, device="cuda",
                                           generator=torch.Generator(device="cuda").manual_seed(s)) for s in seeds])
                gi = sp["guidance_interval"]
                steps = t_grid(sp["steps"], sp["rescale_t"])
                if sd_refine is not None:  # stage 1.2: the grounding LoRAs, conditioned on the first pass's latents
                    if xl is None:
                        raise SystemExit("--pair-refine needs the first pass (--obj-depth learned)")
                    fm.load_state_dict(sd_refine, strict=False)
                    X.set_estimate(fm, xl.to(next(fm.parameters()).dtype))
                    if a.ghost_sigma > 0:  # the first pass's occupancy; the object's blurred about its (learned) crop depth
                        # over the head's calibrated uncertainty (temperature --ghost-sigma, clamped to the trained range)
                        gs_ = min(max(a.ghost_sigma * math.exp(rr_last.get("log_sigma", math.log(0.01))), a.ghost_min),
                                  a.ghost_max)
                        with torch.no_grad():
                            oc_ = (dec(xl.to(ddt)) > 0)[:, 0]
                            gh_ = oc_.float()
                            gh_[1:2] = X.ghost_volume(oc_[1:2], torch.tensor([float(geos["obj"]["L_n"])], device="cuda"),
                                                      gs_)
                        X.set_ghost(fm, X.pack_occ(gh_), torch.tensor([0.0, gs_], device="cuda"), grid)
                        rows[-1]["ghost_sigma"] = gs_
                torch.cuda.synchronize()
                tsec = time.time()
                for t, tp in steps:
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
                X.set_estimate(fm, None)
                IX.set_imgx(fm, None)
                if a.ghost_sigma > 0:
                    X.set_ghost(fm, None)
                torch.cuda.synchronize()
                t_s1 = time.time() - tsec
                occ = (dec(x.to(ddt)) > 0)
                occ_all, base0 = occ, base
                for j, seed in enumerate(seeds):
                    row_name = (a.row if len(seeds) == 1 else f"{a.row}_s{seed}") + (f"_r{rnd + 1}" if a.loop_rounds > 1 else "")
                    base = {**base0, "row": row_name, "seed": seed}
                    occ = occ_all[2 * j:2 * j + 2]
                    meshes_pred, n32 = {}, {}
                    tsec = time.time()
                    for i, p in enumerate(("hand", "obj")):
                        gv, gf = (hv_gt, hf_gt) if p == "hand" else (ov, of_)
                        o64 = occ[i, 0].cpu().numpy()
                        gc = gt_cells(gv, gf, geos[p])
                        inter = (o64 & gc).sum()
                        rows.append({**base, "part": p, "mode": "ss", "ss/iou": inter / max((o64 | gc).sum(), 1),
                                     "ss/precision": inter / max(o64.sum(), 1), "ss/recall": inter / max(gc.sum(), 1),
                                     "ss/n_pred": int(o64.sum()), "ss/n_gt": int(gc.sum()), "box_overlap": overlap,
                                     "exchange_on": float(gate.amax(1)[i] > 0), "inside_frac": float(gate[i].mean()),
                                     "crop_side_mm": float(geos[p]["side_mm"]), "seconds_s1": t_s1})
                        rc = {**base, "part": p, "mode": "cascade512"}
                        V, Fc = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
                        try:
                            if p == "hand" and wilor is not None:
                                raise StopIteration
                            lora.load_lora(pipe.models["shape_slat_flow_model_512"], sd512[p])
                            d32 = torch.nn.functional.max_pool3d(occ[i:i + 1].float(), 2, 2, 0) > 0.5
                            coords = torch.argwhere(d32)[:, [0, 2, 3, 4]].int()
                            rc["n_coords32"] = n32[p] = int(len(coords))
                            cl = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [imgs[p]], coords, **cams[p])
                            torch.manual_seed(seed)
                            slat = pipe.sample_shape_slat(cl, pipe.models["shape_slat_flow_model_512"], coords)
                            mo = pipe.decode_shape_slat(slat, 512)
                            mesh = mo[0][0] if isinstance(mo, tuple) else mo[0]
                            V = C.grid_to_cam(mesh.vertices.float().cpu().numpy(), geos[p])
                            Fc = mesh.faces.long().cpu().numpy()
                            if len(Fc):
                                ps = surface(V, Fc, 40000, 2)[0] * 1000
                                rc.update(fs(ps, gt[p], TAUS_MM))
                                rc.update(contact_scores(ps, gt[p], cmask[p]))
                        except StopIteration:
                            V, Fc = wilor
                            ps = surface(V, Fc, 40000, 2)[0] * 1000
                            rc.update(fs(ps, gt[p], TAUS_MM))
                            rc.update(contact_scores(ps, gt[p], cmask[p]))
                            import trimesh
                            trimesh.Trimesh(V, Fc, process=False).export(out / "fits" / f"{key}__hand__{row_name}_mano.ply")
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
                if a.loop_rounds > 1 and rho_head is not None and xl is not None:
                    # registration on the refined latents of this round -> the next round's object depth
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        mu_r, ls_r = rho_head(x[0:1].float(), x[1:2].float(), *geo_args_loop)
                    rho_n = float(torch.exp(mu_r)[0])
                    rows.append({**base0, "part": "rho", "mode": "loop", "round": rnd + 1, "rho_gt": r_o / r_h,
                                 "rho_in": float(geos["obj"]["r"] / r_h), "rho_next": rho_n,
                                 "log_sigma_next": float(ls_r[0])})
                    print(f"[loop] round {rnd + 1}: rho in {geos['obj']['r'] / r_h:.4f} next {rho_n:.4f} gt {r_o / r_h:.4f}",
                          flush=True)
                    geos["obj"] = with_depth(geos["obj"], rho_n * r_h)
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(keys)}, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    faulthandler.cancel_dump_traceback_later()
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    num = [c for c in df.columns if c.startswith(("f@", "chamfer", "contact/", "ss/", "pen_", "cross", "seconds",
                                                   "mpjpe", "ik_"))]
    print(df.groupby(["part", "mode"])[num].mean().round(3).dropna(axis=1, how="all").to_string(), flush=True)


if __name__ == "__main__":
    main()
