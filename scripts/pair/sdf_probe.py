"""Linear probe: do the paired stage 1 model's tokens know where the partner surface is? GPU (H100), Pixal3D checkout.

Question (deep supervision, step 0): before adding an auxiliary signed-distance head, check whether the trained pair's
residual stream already encodes, at each hand token, the signed distance to the object surface (and at each object
token, the distance to the hand), decodable by a linear map.

Per eval frame (deployed boxes, the eval_pair.py crops):
  x0       the GT stage 1 latent of each part: GT surface cells in its crop grid (eval_pair.gt_cells) -> frozen ss
           encoder (posterior mean); the space the sampler and decoder work in
  x_t      (1 - t) x0 + (sigma_min + (1 - sigma_min) t) eps, t in --ts, eps seeded per frame (same for every config)
  configs  pinit     the pair at init (retrained hand + C1-box object slots, no exchange)
           pair_on   pair_v1, exchange live (box gate as deployed)
           pair_off  pair_v1, exchange off
  features residual stream after blocks --blocks (after the exchange where the block has one), one forward of the
           [hand, obj] pair with the image conditioning (no CFG)
  targets  per token (16^3 cell centre -> camera): signed distance to the partner's GT surface ("partner", mm, + out,
           clipped to +-30) and to its own part's surface ("own", the probe-capacity reference); sign from the nearest
           surface sample's face normal (MANO is open at the wrist, so no inside test)
  tokens   per part: up to --n-near with |partner| < 20 mm, the rest of --n-tok uniform
Fit (after the pass): ridge on standardized features, 2 folds split by sequence (train on one, score on the other),
lambda from a grid (best mean test R^2). Baseline "geom": the same ridge on quadratic features of the token's own
and partner crop-grid positions (crop geometry and shape priors, no image).
Scores per (config, t, block, part, target): R^2, MAE (mm), near MAE and near sign accuracy (|true| < 10 mm), also
on the box-overlap frames only (where the exchange is on).

    python sdf_probe.py --meta meta_val.parquet --obj-geo obj_geo_val.parquet --keys eval_keys.txt \\
        --pair pair.pt --lora-ss-hand h.pt --lora-ss-obj o.pt --out out/
"""
import argparse
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
sys.path.insert(0, str(ROOT / "scripts" / "pair"))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0 import geometry as G  # noqa: E402
from sight_of_hand.joint import boxcrop as BC  # noqa: E402
from sight_of_hand.pair import exchange as X  # noqa: E402
from sight_of_hand.pair import gated_lora as GL  # noqa: E402

CLIP = 30.0
PARTS = ("hand", "obj")


def signed_dist(q, V, F, n=60000, seed=5):
    """Signed distance (m) of points q to a mesh: nearest of n surface samples, sign from that face's normal."""
    import trimesh
    from scipy.spatial import cKDTree
    m = trimesh.Trimesh(V, F, process=False)
    pts, fi = trimesh.sample.sample_surface(m, n, seed=seed)
    d, j = cKDTree(pts).query(q)
    s = np.sign(((q - pts[j]) * m.face_normals[fi[j]]).sum(1))
    s[s == 0] = 1
    return d * s


def fold_of(key):
    return zlib.crc32("__".join(key.split("__")[:2]).encode()) % 2


def quad(P):
    cols = [P[:, i] for i in range(P.shape[1])]
    cols += [P[:, i] * P[:, j] for i in range(P.shape[1]) for j in range(i, P.shape[1])]
    return np.stack(cols, 1).astype(np.float32)


def ridge_scores(Xf, y, fold, masks, lams, torch):
    """Two-fold ridge. Xf (N,D) float16/32, y (N,), fold (N,) in {0,1}, masks {name: (N,) bool} for subset scores.
    Returns the best lambda's pooled out-of-fold scores."""
    if len(np.unique(fold)) < 2:  # too few sequences (smoke runs): split tokens at random instead
        fold = np.random.default_rng(0).integers(0, 2, len(y))
    X_ = torch.as_tensor(np.asarray(Xf, np.float32), device="cuda")
    yt = torch.as_tensor(y, dtype=torch.float64, device="cuda")
    best = None
    for lam in lams:
        pred = torch.zeros_like(yt)
        for f in (0, 1):
            tr = torch.as_tensor(fold != f, device="cuda")
            te = ~tr
            mu, sd = X_[tr].mean(0), X_[tr].std(0)
            sd = torch.where(sd > 1e-6, sd, torch.ones_like(sd))
            A = ((X_[tr] - mu) / sd).double()
            A = torch.cat([A, torch.ones(len(A), 1, device="cuda", dtype=torch.float64)], 1)
            ym = yt[tr]
            reg = lam * len(A) * torch.eye(A.shape[1], device="cuda", dtype=torch.float64)
            reg[-1, -1] = 0
            w = torch.linalg.solve(A.T @ A + reg, A.T @ ym)
            B = ((X_[te] - mu) / sd).double()
            B = torch.cat([B, torch.ones(len(B), 1, device="cuda", dtype=torch.float64)], 1)
            pred[te] = B @ w
        p = pred.cpu().numpy()
        r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if best is None or r2 > best[0]:
            best = (r2, lam, p)
    r2, lam, p = best
    out = {"lambda": lam}
    for name, m in masks.items():
        yy, pp = y[m], p[m]
        if len(yy) < 10:
            continue
        near = np.abs(yy) < 10
        out[f"{name}/n"] = int(m.sum())
        out[f"{name}/r2"] = float(1 - ((pp - yy) ** 2).sum() / max(((yy - yy.mean()) ** 2).sum(), 1e-9))
        out[f"{name}/mae"] = float(np.abs(pp - yy).mean())
        out[f"{name}/near_mae"] = float(np.abs(pp - yy)[near].mean()) if near.any() else np.nan
        sg = near & (np.abs(yy) > 1)
        out[f"{name}/near_sign_acc"] = float((np.sign(pp[sg]) == np.sign(yy[sg])).mean()) if sg.any() else np.nan
    return out, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--obj-geo", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--hand-pad", type=float, default=1.5)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--lora-ss-hand", required=True)
    ap.add_argument("--lora-ss-obj", required=True)
    ap.add_argument("--ts", default="0.2,0.5,0.8")
    ap.add_argument("--blocks", default="7,15,27,29")
    ap.add_argument("--n-tok", type=int, default=256)
    ap.add_argument("--n-near", type=int, default=160)
    ap.add_argument("--box-dilate", type=float, default=1.1)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--xrank", type=int, default=128)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--feat-dir", default="/workspace/sdf_feats")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import boto3
    import torch
    sys.path.insert(0, os.environ.get("PX", "."))
    from encode_b0 import SS_ENC, Meshes, full_rgba  # noqa: E402
    from eval_b0 import BUCKET, load_sample_raw  # noqa: E402
    from eval_pair import gt_cells  # noqa: E402
    from pixal3d import models
    torch.set_grad_enabled(False)
    out, fd = Path(a.out), Path(a.feat_dir)
    out.mkdir(parents=True, exist_ok=True)
    fd.mkdir(parents=True, exist_ok=True)
    ts = [float(t) for t in a.ts.split(",")]
    blocks = [int(b) for b in a.blocks.split(",")]
    cfgs = ("pinit", "pair_on", "pair_off")
    s3 = boto3.client("s3")
    keys = sorted(Path(a.keys).read_text().split())
    meta = pd.read_parquet(a.meta).set_index("key")
    geo_o_tab = pd.read_parquet(a.obj_geo).set_index("key")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    idx = idx.set_index("key")
    keys = [k for k in keys if k in meta.index and k in geo_o_tab.index and k in idx.index]
    if a.limit:
        keys = keys[:a.limit]
    print(f"{len(keys)} frames", flush=True)

    import pixal3d.pipelines.rembg as rembg
    from eval_b0 import _NoRembg
    rembg.BiRefNet = _NoRembg
    import inference as inf  # Pixal3D/inference.py; stage 1 only (no NAF / NATTEN, so no sm90 needed)
    pipe = inf.Pixal3DImageTo3DPipeline.from_pretrained("TencentARC/Pixal3D")
    pipe.image_cond_model_ss = inf.build_image_cond_model(inf.IMAGE_COND_CONFIGS["ss"])
    pipe.low_vram = False
    pipe.cuda()
    pipe.image_cond_model_ss.cuda()
    fm = pipe.models["sparse_structure_flow_model"]
    enc = models.from_pretrained(SS_ENC).eval().cuda()
    edt = next(enc.parameters()).dtype
    GL.inject(fm, a.rank, a.alpha)
    GL.add_part_embedding(fm)
    X.install(fm, every=a.every, rank=a.xrank)
    fm.to("cuda")
    own = [k for k in fm.state_dict() if "lora_A" in k or "lora_B" in k or "pair_" in k]
    GL.load_slot(fm, torch.load(a.lora_ss_hand, map_location="cuda"), "hand")
    GL.load_slot(fm, torch.load(a.lora_ss_obj, map_location="cuda"), "obj")
    sd_all = fm.state_dict()
    for k in own:  # exchange and part embedding at their init (zero up-projection / zero embedding)
        if "pair_" in k and ("up.weight" in k or "pair_part_emb" in k):
            sd_all[k].zero_()
    S = {"pinit": {k: sd_all[k].clone() for k in own}}
    sd = torch.load(a.pair, map_location="cuda")
    miss = set(own) - set(sd)
    if miss:
        raise KeyError(f"pair checkpoint lacks {sorted(miss)[:5]}")
    S["pair"] = {k: sd[k].to(sd_all[k].dtype) for k in own}
    fdt = next(fm.parameters()).dtype
    feats = {}

    def hook_for(b):
        def hook(module, args, o):
            feats[b] = o.detach()
        return hook

    for b in blocks:  # registered after the exchange hooks, so a block's features include its exchange
        fm.blocks[b].register_forward_hook(hook_for(b))
    labels2 = X.pair_labels(1, "cuda")
    cc = X.cell_centres(16).numpy().astype(np.float64)
    meshes = Meshes(a.data)
    nmax = len(keys) * 2 * a.n_tok
    mm = {(c, t, b): np.lib.format.open_memmap(fd / f"{c}_t{t}_b{b}.npy", "w+", np.float16, (nmax, fm.model_channels))
          for c in cfgs for t in ts for b in blocks}
    toks, n, t0, sign_check = [], 0, time.time(), []
    for sh, ks in idx.loc[keys].reset_index().groupby("shard")["key"].apply(list).to_dict().items():
        raw = load_sample_raw(s3, a.prefix, sh, set(ks))
        for key in ks:
            if key not in raw:
                continue
            try:
                z = np.load(io.BytesIO(raw[key]["npz"]))
                _, _, _, (hv, hf), (ov, of_) = meshes.soup(z)
                K = z["K"].astype(np.float64)
                m = meta.loc[key]
                geos = {"obj": C.from_record(geo_o_tab.loc[key].to_dict())}
                geos["hand"] = BC.box_crop(m["box_hand"], K, BC.part_distance(hv), a.hand_pad, 512)
                rgba = full_rgba(raw[key]["jpg"], raw[key]["png"])
                conds, x0 = {}, []
                for p in PARTS:
                    im = C.crop_image(rgba, K, geos[p]).astype(np.float32)
                    img = Image.fromarray((im[..., :3] * (im[..., 3:] / 255.0)).astype(np.uint8))
                    conds[p] = pipe.get_proj_cond_ss([img], camera_angle_x=geos[p]["camera_angle_x"], distance=G.D_N,
                                                     mesh_scale=geos[p]["mesh_scale"])["cond"]
                    gv, gf = (hv, hf) if p == "hand" else (ov, of_)
                    occ = torch.from_numpy(gt_cells(gv, gf, geos[p])).float().cuda()[None, None]
                    x0.append(enc(occ.to(edt), sample_posterior=False).float())
                x0 = torch.cat(x0)
                pos = {k: torch.cat([conds["hand"][k], conds["obj"][k]]) for k in conds["hand"]}
                tt = lambda v: torch.as_tensor(np.asarray(v), device="cuda").float()  # noqa: E731
                R = torch.stack([tt(geos["hand"]["R"]), tt(geos["obj"]["R"])])
                rr = torch.stack([tt(geos["hand"]["r"]), tt(geos["obj"]["r"])]).view(2)
                Ln = torch.stack([tt(geos["hand"]["L_n"]), tt(geos["obj"]["L_n"])]).view(2)
                grid, inside = X.pair_grids(R, rr, Ln)
                overlap = bool(X.boxes_overlap(tt(m["box_hand"])[None], tt(m["box_obj"])[None], a.box_dilate)[0])
                gate = X.pair_gate(inside, torch.tensor([overlap], device="cuda"))
                # targets and token choice
                sel, rec = {}, {}
                rng = np.random.default_rng(zlib.crc32(key.encode()))
                for i, p in enumerate(PARTS):
                    q = PARTS[1 - i]
                    pc = C.grid_to_cam(cc, geos[p])
                    mv = {"hand": (hv, hf), "obj": (ov, of_)}
                    dp = np.clip(signed_dist(pc, *mv[q]) * 1000, -CLIP, CLIP)
                    do = np.clip(signed_dist(pc, *mv[p]) * 1000, -CLIP, CLIP)
                    near = np.flatnonzero(np.abs(dp) < 20)
                    near = rng.permutation(near)[:a.n_near]
                    rest = np.setdiff1d(np.arange(len(cc)), near)
                    s_ = np.r_[near, rng.permutation(rest)[:a.n_tok - len(near)]]
                    sel[p] = s_
                    gq = C.cam_to_grid(pc[s_], geos[q])
                    rec[p] = pd.DataFrame({"key": key, "part": p, "tok": s_, "partner": dp[s_], "own": do[s_],
                                           "overlap": overlap, "inside": inside[i].cpu().numpy()[s_],
                                           "fold": fold_of(key), **{f"g{j}": cc[s_, j] for j in range(3)},
                                           **{f"gp{j}": gq[:, j] for j in range(3)}})
                    if p == "obj" and len(sign_check) < 400:  # sign convention check against a closed mesh test
                        import trimesh
                        ins = trimesh.Trimesh(ov, of_, process=False).contains(pc[s_[:32]])
                        sign_check += list((np.asarray(do[s_[:32]]) < 0) == ins)
                g = torch.Generator(device="cuda").manual_seed(zlib.crc32(key.encode()))
                for t in ts:
                    eps = torch.randn(x0.shape, device="cuda", generator=g)
                    xt = (1 - t) * x0 + (1e-5 + (1 - 1e-5) * t) * eps
                    for c in cfgs:
                        fm.load_state_dict(S["pinit" if c == "pinit" else "pair"], strict=False)
                        GL.set_parts(fm, labels2)
                        X.set_exchange(fm, labels2, grid, gate, None, enabled=(c == "pair_on"))
                        feats.clear()
                        fm(xt.to(fdt), torch.full((2,), 1000 * t, device="cuda"), pos)
                        for b in blocks:
                            f = torch.cat([feats[b][i, torch.as_tensor(sel[p], device="cuda")] for i, p in
                                           enumerate(PARTS)]).half().cpu().numpy()
                            mm[(c, t, b)][n:n + len(f)] = f
                k_ = sum(len(sel[p]) for p in PARTS)
                for p in PARTS:
                    toks.append(rec[p])
                n += k_
            except Exception as e:
                print(f"[error] {key}: {e!r}", flush=True)
                continue
            if len(toks) % 40 == 0:
                print(f"{len(toks) // 2}/{len(keys)} frames, {n} tokens, {time.time() - t0:.0f}s", flush=True)
    T = pd.concat(toks, ignore_index=True)
    assert len(T) == n
    T.to_parquet(out / "tokens.parquet")
    print(f"pass done: {len(T)} tokens, {time.time() - t0:.0f}s; own-sign vs contains agreement "
          f"{np.mean(sign_check):.3f} on {len(sign_check)}", flush=True)

    lams = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    res = []
    fold = T["fold"].values
    for p in PARTS:
        mp = (T["part"] == p).values
        Tp = T[mp]
        masks = {"all": np.ones(mp.sum(), bool), "overlap": Tp["overlap"].values,
                 "inside": Tp["inside"].values.astype(bool)}
        geom = quad(Tp[[f"g{j}" for j in range(3)] + [f"gp{j}" for j in range(3)]].values)
        for tgt in ("partner", "own"):
            y = Tp[tgt].values.astype(np.float64)
            r, _ = ridge_scores(geom, y, fold[mp], masks, lams, torch)
            res.append({"config": "geom", "t": np.nan, "block": -1, "part": p, "target": tgt, **r})
            for c in cfgs:
                for t in ts:
                    for b in blocks:
                        Xf = np.asarray(mm[(c, t, b)][:n])[mp]
                        r, _ = ridge_scores(Xf, y, fold[mp], masks, lams, torch)
                        res.append({"config": c, "t": t, "block": b, "part": p, "target": tgt, **r})
                        print(f"{p} {tgt} {c} t{t} b{b}: R2 {r['all/r2']:.3f} MAE {r['all/mae']:.2f} near MAE "
                              f"{r['all/near_mae']:.2f} sign {r['all/near_sign_acc']:.3f}", flush=True)
            pd.DataFrame(res).to_csv(out / "probe.csv", index=False)
    df = pd.DataFrame(res)
    df.to_csv(out / "probe.csv", index=False)
    json.dump({"frames": int(T.key.nunique()), "tokens": int(len(T)), "sign_check": float(np.mean(sign_check)),
               "seconds": time.time() - t0}, open(out / "summary.json", "w"))
    cols = ["all/r2", "all/mae", "all/near_mae", "all/near_sign_acc", "overlap/r2", "overlap/near_mae"]
    print(df[df.target == "partner"].pivot_table(index=["part", "t", "block"], columns="config", values="all/r2")
          .round(3).to_string(), flush=True)
    print(df.groupby(["part", "target", "config"])[cols].max().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
