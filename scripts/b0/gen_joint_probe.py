"""MANO joints from GENERATED hand latents: the joint probe (joint_probe.py, warm checkpoint) on the C1 hand LoRAs'
stage 2 output, vs the same probe on the clean (GT-encoded) latent of the same frame. GPU; Pixal3D checkout.

Right-hand frames of eval_b0's val set (stratified + paired, as eval_crop.py). Per frame, three latents in the hand cube:
  clean       GT-encoded 512 latent (what the probe was trained on)
  gt512       stage 2 (C1 hand LoRA) sampled on the GT 32^3 coordinates
  cascade512  stage 1 -> 32^3 -> stage 2 (C1 hand LoRAs): the real pipeline
Joint labels for generated tokens: the part of the nearest GT hand-surface sample (generated tokens need not lie on the
GT surface). Joint metrics in mm vs the shard's 21 DexYCB joints (crop frame, oracle crop as in C1).

    python gen_joint_probe.py --val-hand /workspace/ch/val --val-b0 /workspace/b0/val --amodal-index ... \\
        --lora-ss ss.pt --lora-512 512.pt --probe joint_probe_warm.pt --mano .../models --out out/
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0.mano_fit import _load_pkl  # noqa: E402
from encode_b0 import apply_filters  # noqa: E402
from eval_b0 import BUCKET, build_pipeline, load_sample_raw, pick_eval_set  # noqa: E402
from eval_crop import LAT, crop_input  # noqa: E402
from joint_probe import MANO_PARTS, _surface, decode, joint_metrics, make_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-hand", required=True)
    ap.add_argument("--val-b0", required=True)
    ap.add_argument("--amodal-index", required=True)
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--lora-ss", required=True)
    ap.add_argument("--lora-512", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--mano", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--n-strat", type=int, default=200)
    ap.add_argument("--n-paired", type=int, default=25)
    ap.add_argument("--min-inside", type=float, default=0.5)
    ap.add_argument("--d-min", type=float)
    ap.add_argument("--d-max", type=float)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.n_stress, a.lora_1024 = 0, None
    import boto3
    import torch
    import torch.nn as nn
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.environ.get("PX", "."))
    torch.set_grad_enabled(False)
    s3 = boto3.client("s3")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vh = Path(a.val_hand)
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    kept, _ = apply_filters(idx, "val", a)
    kept = kept[[(Path(a.val_b0) / LAT.format(res=1024) / k).exists() and (vh / LAT.format(res=512) / k).exists()
                 for k in kept.key]]
    vidx, sets = pick_eval_set(idx, set(kept.key), a)
    keys = [k for k in sets if vidx.loc[k].side == "right"]
    si, sn = map(int, a.shard.split("/"))
    keys = keys[si::sn]
    print(f"right-hand eval frames: {len(keys)}", flush=True)
    a.lora_ss, a.lora_512 = a.lora_ss, a.lora_512
    pipe = build_pipeline(a)
    ck = torch.load(a.probe, map_location="cuda", weights_only=False)
    probe = make_model(torch, nn).cuda().eval()
    probe.load_state_dict(ck["model"])
    mu, sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
    m = _load_pkl(Path(a.mano) / "MANO_RIGHT.pkl")
    Fm, part_of = np.asarray(m["f"], np.int64), np.asarray(m["weights"]).argmax(1)
    rng = np.random.default_rng(0)

    def run_probe(co, fe, Jg, gS, gL, side):
        x = torch.from_numpy((fe.astype(np.float32) - mu) / sd)[None].cuda()
        c = torch.from_numpy(co.astype(np.float32))[None].cuda()
        pad = torch.zeros(1, len(co), dtype=torch.bool, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            lp, sc, off = probe(x, c * 2 + 0.5, pad)
        Jp = decode(sc, off, c, pad, torch)[0].cpu().numpy()
        y = gL[cKDTree(gS).query((co + 0.5) / 32 - 0.5)[1]]          # nearest GT surface sample's part
        yp = lp[0].float().argmax(-1).cpu().numpy()
        r = {"part_acc": float((yp == y).mean()), "n_tokens": int(len(co))}
        r.update({k: v for k, v in joint_metrics(Jp[None], Jg[None], np.array([side])).items() if not isinstance(v, dict)})
        r["per_joint"] = np.linalg.norm((Jp - Jg) * side, axis=-1)
        return r, yp, y

    rows, per_joint, conf = [], {k: [] for k in ("clean", "gt512", "cascade512")}, {}
    t0 = time.time()
    for sh, ks in vidx.loc[keys].groupby("shard").apply(lambda g: list(g.index)).to_dict().items():
        raw = load_sample_raw(s3, a.prefix, sh, set(ks))
        for key in ks:
            if key not in raw:
                continue
            row = vidx.loc[key]
            z = np.load(io.BytesIO(raw[key]["npz"]))
            image, geo = crop_input(vh, key)
            Jg = C.cam_to_grid(z["joints"].astype(np.float64), geo)
            P, lab = _surface(z["hand_v"].astype(np.float64), Fm, part_of, 30000, rng)
            gS = C.cam_to_grid(P, geo)
            side = geo["side_mm"]
            cam = dict(camera_angle_x=geo["camera_angle_x"], distance=1.0, mesh_scale=geo["mesh_scale"])
            zl = np.load(vh / LAT.format(res=512) / key / "view00.npz")
            lat = {"clean": (zl["coords"].astype(np.int64), zl["feats"])}
            torch.manual_seed(a.seed)
            cond_ss = pipe.get_proj_cond_ss([image], **cam)
            for mode in ("gt512", "cascade512"):
                if mode == "gt512":
                    c = lat["clean"][0]
                    coords = torch.cat([torch.zeros(len(c), 1, dtype=torch.int32), torch.from_numpy(c.astype(np.int32))], 1).cuda()
                else:
                    torch.manual_seed(a.seed)
                    coords = pipe.sample_sparse_structure(cond_ss, 32, 1)
                cl = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [image], coords, **cam)
                torch.manual_seed(a.seed)
                slat = pipe.sample_shape_slat(cl, pipe.models["shape_slat_flow_model_512"], coords)
                lat[mode] = (slat.coords[:, 1:].cpu().numpy().astype(np.int64), slat.feats.float().cpu().numpy())
            base = {"key": key, "set": sets[key], "occ_bin": str(row.occ_bin), "hand_hidden": float(row.hand_hidden),
                    "crop_side_mm": side}
            for mode, (co, fe) in lat.items():
                r, yp, y = run_probe(co, fe, Jg, gS, lab, side)
                per_joint[mode].append(r.pop("per_joint"))
                cm = conf.setdefault(mode, np.zeros((16, 16), np.int64))
                np.add.at(cm, (y, yp), 1)
                rows.append({**base, "latent": mode, **r})
            if len(rows) % 30 == 0:
                print(f"{len(rows) // 3}/{len(keys)} frames, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    np.savez_compressed(out / "per_joint_conf.npz", **{f"pj_{k}": np.stack(v) for k, v in per_joint.items()},
                        **{f"conf_{k}": v for k, v in conf.items()}, parts=np.array(MANO_PARTS))
    num = ["part_acc", "mpjpe_mm", "rr_mpjpe_mm", "pa_mpjpe_mm", "pck@5mm", "pck@10mm", "pck@20mm", "tips_mm", "n_tokens"]
    print(df.groupby("latent")[num].mean().round(3).to_string(), flush=True)
    print(df.groupby(["latent", "occ_bin"])[["part_acc", "mpjpe_mm", "pa_mpjpe_mm", "pck@10mm"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
