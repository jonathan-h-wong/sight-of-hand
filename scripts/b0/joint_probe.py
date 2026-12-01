"""MANO joints from the shape latent: a token classifier / joint locator on clean (GT-encoded) C1 hand-crop latents.
GPU. Right hands only.

Input   the C1 hand crop's 512 shape latent (32^3 cells of the hand's own cube, ~5.5 mm per cell, ~1.9K tokens), each
        token = frozen 32-d latent (normalized with train statistics) + Fourier position (the cell centre on the
        64-scale the pretrained probe used: 2 c + 0.5).
Model   vae_probe_v2's global-attention part classifier (6 layers, d 256, full self-attention over all tokens),
        optionally warm-started from its hand / object / mixed checkpoint (--init), with two new heads:
          part   16-way: the MANO (right) joint whose bone the token's surface is skinned to (argmax LBS weight)
          joints for each of the 21 DexYCB joints a per-token score and 3-D offset; joint = sum_i softmax_i(score)
                 (cell centre_i + offset_i): a soft-argmax vote over the tokens (positions in the crop grid)
Labels  hand surface (MANO right faces, 30K area samples, each labelled with its nearest-barycentric vertex's part)
        in the crop grid; a token's label = majority of the samples inside it, else the nearest sample's label.
        Joints: the shard's 21 DexYCB joints (camera metres) -> crop grid. mm = grid units x crop side (mm).
Metrics (val, right hands): token part accuracy / balanced accuracy, MPJPE (crop frame = camera frame up to the oracle
        crop), root-relative MPJPE, PA-MPJPE, PCK@{5,10,20} mm, per-joint error; a mean-pose baseline.

    python joint_probe.py --crop-root /workspace/ch --mano /workspace/data/mano/mano_v1_2/models --out runs/jp \\
        --init attn_latent_hard3.pt --tag warm
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.b0 import crop as C  # noqa: E402

BUCKET = "xray-hands"
LAT = "shape_latents/shape_enc_next_dc_f16c32_fp16_512_view"
JOINTS = ["wrist"] + [f"{f}_{j}" for f in ("thumb", "index", "middle", "ring", "little") for j in ("mcp", "pip", "dip", "tip")]
MANO_PARTS = ["wrist", "index1", "index2", "index3", "middle1", "middle2", "middle3", "pinky1", "pinky2", "pinky3",
              "ring1", "ring2", "ring3", "thumb1", "thumb2", "thumb3"]
A = {}


# ---------------------------------------------------------------- labels (CPU pool)
def _init(mano, prefix, roots):
    from sight_of_hand.b0.mano_fit import _load_pkl
    m = _load_pkl(Path(mano) / "MANO_RIGHT.pkl")
    A.update(F=np.asarray(m["f"], np.int64), part=np.asarray(m["weights"]).argmax(1), prefix=prefix, roots=roots)


def _surface(V, F, part, n, rng):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    w = np.stack([1 - u - v, u, v], 1)
    lab = part[F[f, w.argmax(1)]]
    return a[f] * w[:, :1] + b[f] * w[:, 1:2] + c[f] * w[:, 2:], lab


def _shard(job):
    import boto3
    from scipy.spatial import cKDTree
    sh, keys = job
    keys = set(keys)
    s3 = boto3.client("s3")
    body = io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{A['prefix']}/shards/{sh}")["Body"].read())
    rng = np.random.default_rng(0)
    out = []
    with tarfile.open(fileobj=body) as tf:
        for m in tf:
            if not m.name.endswith(".npz") or m.name[:-4] not in keys:
                continue
            key = m.name[:-4]
            z = np.load(io.BytesIO(tf.extractfile(m).read()))
            root = A["roots"][key]
            d = Path(root) / LAT / key
            geo = C.from_record(json.loads((d / "view00_scale.json").read_text()))
            zl = np.load(d / "view00.npz")
            co, fe = zl["coords"].astype(np.int64), zl["feats"].astype(np.float16)
            P, lab = _surface(z["hand_v"].astype(np.float64), A["F"], A["part"], 30000, rng)
            g = C.cam_to_grid(P, geo)
            cell = np.clip(np.floor((g + 0.5) * 32).astype(np.int64), 0, 31)
            lin = cell[:, 0] * 1024 + cell[:, 1] * 32 + cell[:, 2]
            tl = co[:, 0] * 1024 + co[:, 1] * 32 + co[:, 2]
            y = np.full(len(co), -1, np.int64)
            order = np.argsort(lin)
            ls, labs = lin[order], lab[order]
            for i, t in enumerate(tl):  # majority label of the samples in the token
                lo, hi = np.searchsorted(ls, t), np.searchsorted(ls, t, "right")
                if hi > lo:
                    y[i] = np.bincount(labs[lo:hi], minlength=16).argmax()
            miss = y < 0
            if miss.any():  # tokens with no surface sample inside (dual-grid neighbours): nearest sample's label
                cen = (co[miss] + 0.5) / 32 - 0.5
                y[miss] = lab[cKDTree(g).query(cen)[1]]
            out.append({"key": key, "coords": co.astype(np.uint8), "feats": fe, "part": y.astype(np.int8),
                        "joints": C.cam_to_grid(z["joints"].astype(np.float64), geo).astype(np.float32),
                        "side_mm": np.float32(geo["side_mm"]), "inside": float((miss == 0).mean())})
    return out


def build(split, a, idx):
    root = Path(a.crop_root) / split
    v = idx[(idx.split == split) & (idx.side == "right")]
    v = v[[(root / LAT / k / "view00.npz").exists() for k in v.key]]
    if a.limit:
        v = v.head(a.limit)
    roots = {k: str(root) for k in v.key}
    jobs = list(v.groupby("shard").key.apply(list).items())
    with Pool(a.workers, initializer=_init, initargs=(a.mano, a.prefix, roots)) as p:
        recs = [r for rs in p.imap_unordered(_shard, jobs) for r in rs]
    print(f"{split}: {len(recs)} right-hand frames, tokens median {np.median([len(r['part']) for r in recs]):.0f}, "
          f"tokens with surface samples {np.mean([r['inside'] for r in recs]):.3f}", flush=True)
    return recs


# ---------------------------------------------------------------- model
def make_model(torch, nn, d=256, layers=6, heads=8):
    class FourierPos(nn.Module):  # vae_probe_v2 / train_global.py, unchanged (state-dict compatible)
        def __init__(self, d, nfreq=16, res=64):
            super().__init__()
            self.register_buffer("f", (2.0 ** torch.linspace(0, np.log2(res), nfreq)) * np.pi / res)
            self.lin = nn.Linear(3 + 6 * nfreq, d)

        def forward(self, c):
            x = c[..., None] * self.f
            return self.lin(torch.cat([c / 64.0, torch.sin(x).flatten(-2), torch.cos(x).flatten(-2)], -1))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(32, d)
            self.pos = FourierPos(d)
            L = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, activation="gelu", batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(L, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.part = nn.Linear(d, 16)
            self.joint = nn.Linear(d, 21 * 4)

        def forward(self, x, c64, pad):
            h = self.body(self.inp(x) + self.pos(c64), src_key_padding_mask=pad)
            h = self.norm(h)
            j = self.joint(h).unflatten(-1, (21, 4))
            return self.part(h), j[..., 0], j[..., 1:]

    return Net()


def load_init(model, path, torch):
    """vae_probe_v2 checkpoint ({state_dict, mu, sd, config, classes}; our own file in the project bucket, hence
    weights_only=False for its numpy normalization stats). Returns (n loaded, n total, mu, sd)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    own = model.state_dict()
    take = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and k.startswith(("inp.", "pos.", "body."))}
    if "head.0.weight" in sd:  # the old head's LayerNorm -> our final norm
        take.update({"norm.weight": sd["head.0.weight"], "norm.bias": sd["head.0.bias"]})
    model.load_state_dict(take, strict=False)
    mu = np.asarray(ck["mu"], np.float32) if "mu" in ck else None
    return len(take), len(own), mu, (np.asarray(ck["sd"], np.float32) if "sd" in ck else None)


def batches(recs, order, bs, mu, sd, torch, dev):
    for s in range(0, len(order), bs):
        rs = [recs[i] for i in order[s:s + bs]]
        n = max(len(r["part"]) for r in rs)
        B = len(rs)
        x = np.zeros((B, n, 32), np.float32)
        c = np.zeros((B, n, 3), np.float32)
        y = np.full((B, n), -1, np.int64)
        pad = np.ones((B, n), bool)
        for b, r in enumerate(rs):
            k = len(r["part"])
            x[b, :k] = (r["feats"].astype(np.float32) - mu) / sd
            c[b, :k] = r["coords"]
            y[b, :k] = r["part"]
            pad[b, :k] = False
        J = np.stack([r["joints"] for r in rs])
        side = np.array([r["side_mm"] for r in rs], np.float32)
        t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
        yield t(x), t(c), t(y), t(pad), t(J), t(side), rs


def decode(score, off, c, pad, torch):
    """soft-argmax joint vote; cell centres in the crop grid ([-0.5, 0.5]); offsets in cell units"""
    cen = (c + 0.5) / 32 - 0.5
    s = score.float().masked_fill(pad[..., None], float("-inf"))
    w = torch.softmax(s, 1)                                    # [B, N, 21]
    p = cen[:, :, None, :] + off.float() / 32                  # [B, N, 21, 3]
    return (w[..., None] * p).sum(1)                           # [B, 21, 3]


def procrustes(P, G):
    mp, mg = P.mean(0), G.mean(0)
    X, Y = P - mp, G - mg
    U, S, Vt = np.linalg.svd(X.T @ Y)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (X ** 2).sum()
    return s * X @ R + mg


def joint_metrics(pred, gt, side):
    """pred / gt [M, 21, 3] in grid units, side [M] mm per grid unit -> metrics in mm"""
    P, Gt = pred * side[:, None, None], gt * side[:, None, None]
    e = np.linalg.norm(P - Gt, axis=-1)
    rr = np.linalg.norm((P - P[:, :1]) - (Gt - Gt[:, :1]), axis=-1)
    pa = np.stack([np.linalg.norm(procrustes(p, g) - g, axis=-1) for p, g in zip(P, Gt)])
    out = {"mpjpe_mm": float(e.mean()), "mpjpe_median_mm": float(np.median(e)),
           "rr_mpjpe_mm": float(rr[:, 1:].mean()), "pa_mpjpe_mm": float(pa.mean())}
    for t in (5, 10, 20):
        out[f"pck@{t}mm"] = float((e <= t).mean())
    out["per_joint_mm"] = {n: float(e[:, i].mean()) for i, n in enumerate(JOINTS)}
    out["tips_mm"] = float(e[:, [4, 8, 12, 16, 20]].mean())
    return out


def evaluate(model, recs, mu, sd, torch, dev, bs):
    model.eval()
    yp, yt, J, Jg, S = [], [], [], [], []
    with torch.no_grad():
        for x, c, y, pad, Jt, side, _ in batches(recs, np.arange(len(recs)), bs, mu, sd, torch, dev):
            with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda"):
                lp, sc, off = model(x, c * 2 + 0.5, pad)
            ok = ~pad
            yp.append(lp.float().argmax(-1)[ok].cpu().numpy())
            yt.append(y[ok].cpu().numpy())
            J.append(decode(sc, off, c, pad, torch).cpu().numpy())
            Jg.append(Jt.cpu().numpy())
            S.append(side.cpu().numpy())
    yp, yt = np.concatenate(yp), np.concatenate(yt)
    rec = [float((yp[yt == k] == k).mean()) for k in range(16) if (yt == k).any()]
    out = {"part_acc": float((yp == yt).mean()), "part_bal_acc": float(np.mean(rec)),
           "part_recall": {MANO_PARTS[k]: float((yp[yt == k] == k).mean()) for k in range(16) if (yt == k).any()},
           "part_majority_acc": float(np.bincount(yt).max() / len(yt))}
    out.update(joint_metrics(np.concatenate(J), np.concatenate(Jg), np.concatenate(S)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crop-root", required=True, help="C1 hand-crop encoding root holding train/ and val/")
    ap.add_argument("--mano", required=True)
    ap.add_argument("--prefix", default="train/b0_dexycb_s0_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="warm,scratch", help="warm (--init) and/or scratch")
    ap.add_argument("--init", help="vae_probe_v2 checkpoint (attn_latent_hard3.pt)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=0.1, help="joint L1 weight per mm")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-split", default="train", help="(smoke tests: val)")
    a = ap.parse_args()
    import boto3
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(io.BytesIO(boto3.client("s3").get_object(Bucket=BUCKET, Key=f"{a.prefix}/index.parquet")["Body"].read()))
    t0 = time.time()
    tr, va = build(a.train_split, a, idx), build("val", a, idx)
    print(f"labels built in {time.time() - t0:.0f}s", flush=True)
    allz = np.concatenate([r["feats"] for r in tr]).astype(np.float64)
    mu, sd = allz.mean(0).astype(np.float32), (allz.std(0) + 1e-6).astype(np.float32)
    del allz
    # mean-pose baseline: the mean train joints in the crop grid
    mean_j = np.mean([r["joints"] for r in tr], 0)
    report = {"n_train": len(tr), "n_val": len(va),
              "baseline_mean_pose": joint_metrics(np.repeat(mean_j[None], len(va), 0), np.stack([r["joints"] for r in va]),
                                                  np.array([r["side_mm"] for r in va]))}
    yt = np.concatenate([r["part"] for r in va])
    report["baseline_majority_part_acc"] = float(np.bincount(yt[yt >= 0]).max() / (yt >= 0).sum())
    print("mean-pose baseline:", {k: round(v, 2) for k, v in report["baseline_mean_pose"].items() if k != "per_joint_mm"},
          flush=True)
    rng = np.random.default_rng(0)
    for tag in a.runs.split(","):
        torch.manual_seed(0)
        model = make_model(torch, nn).to(dev)
        mu_r, sd_r = mu, sd
        if tag == "warm":
            n, m, mu0, sd0 = load_init(model, a.init, torch)
            if mu0 is not None:  # the input normalization the pretrained weights were trained with
                mu_r, sd_r = mu0, sd0
            print(f"[{tag}] warm start: {n} of {m} tensors from {a.init}; pretrained latent stats: {mu0 is not None}",
                  flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
        steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 1, pct_start=0.05)
        log = []
        for ep in range(a.epochs):
            model.train()
            te, ls = time.time(), []
            for x, c, y, pad, Jt, side, _ in batches(tr, rng.permutation(len(tr)), a.bs, mu_r, sd_r, torch, dev):
                with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda"):
                    lp, sc, off = model(x, c * 2 + 0.5, pad)
                lc = F.cross_entropy(lp.float().flatten(0, 1), y.flatten(), ignore_index=-1)
                Jp = decode(sc, off, c, pad, torch)
                lj = ((Jp - Jt).abs().sum(-1) * side[:, None]).mean()
                loss = lc + a.lam * lj
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ls.append((lc.item(), lj.item()))
            m = evaluate(model, va, mu_r, sd_r, torch, dev, a.bs)
            l = np.mean(ls, 0)
            log.append({"epoch": ep, "loss_part": float(l[0]), "loss_joint_mm": float(l[1]), "sec": time.time() - te,
                        **{k: v for k, v in m.items() if not isinstance(v, dict)}})
            print(f"[{tag}] ep {ep} loss part {l[0]:.3f} joint {l[1]:.2f} mm | val part acc {m['part_acc']:.3f} "
                  f"bal {m['part_bal_acc']:.3f} | MPJPE {m['mpjpe_mm']:.2f} rr {m['rr_mpjpe_mm']:.2f} PA "
                  f"{m['pa_mpjpe_mm']:.2f} PCK10 {m['pck@10mm']:.3f} ({time.time() - te:.0f}s)", flush=True)
        report[tag] = {"final": m, "log": log}
        torch.save({"model": model.state_dict(), "mu": mu_r, "sd": sd_r}, out / f"joint_probe_{tag}.pt")
        json.dump(report, open(out / "report.json", "w"), indent=1)
    print(json.dumps({k: (v["final"] if isinstance(v, dict) and "final" in v else v) for k, v in report.items()},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
