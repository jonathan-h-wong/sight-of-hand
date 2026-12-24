"""Train the learned-registration head (sight_of_hand.pair.rho_head) on encoded stage 1 latents. GPU (any).

Data   per part, the box-crop encodings' ss64 latents <root>/<split>/ss_latents/<SS_NAME>/<key>/view00.npz (z: 8 x
       16^3, the VAE latent the decoder reads) and the crop records (crop_geo_*.parquet: R, r, L_n). Target
       y = log(r_obj / r_hand) from the records (r = the GT part distance the crops were cut at); inputs are r-free.
       Training inputs are the GT latents with flow noise: z' = (1 - t) z + t eps, t ~ U(0, --noise-max) per part, a
       stand-in for the gap between encoded and sampled latents (eval on sampled latents: eval_pair --obj-depth learned).
Loss   Gaussian NLL of log rho (mu, log sigma); AdamW, warmup + cosine.
Val    clean val latents: |rho_hat / rho - 1| median / p90 (percent), against rho = 1 (object at the hand's depth) and
       rho = the train median; sigma calibration (fraction with |y - mu| < sigma; 0.68 if calibrated).
Saves  <out>/rho_head.pt ({"model": state dict, "args": ...}), <out>/val_pred.parquet, <out>/log.jsonl.

    python train_rho.py --hand-root /workspace/ch --obj-root /workspace/co --hand-geo 'ch_geo/*.parquet' \\
        --obj-geo 'co_geo/*.parquet' --out out/rho
"""
import argparse
import glob
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.pair.rho_head import gap_nll, build_head, nll, sweep_ce  # noqa: E402

SS_NAME = "ss_enc_conv3d_16l8_fp16_64_view"


def geo_table(pattern):
    fs = sorted(glob.glob(pattern))
    if not fs:
        raise FileNotFoundError(pattern)
    df = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates("key").set_index("key")
    out = {}
    for k, rec in df.iterrows():
        g = C.from_record(rec.to_dict())
        out[k] = (g["R"].astype(np.float32), float(g["r"]), float(g["L_n"]))
    return out


def lat_keys(root, split):
    d = Path(root) / split / "ss_latents" / SS_NAME
    return {p.parent.name: p for p in d.glob("*/view00.npz")}


IMG = {"size": 0, "lazy": False}  # size: --img-size when the head reads images (v3); lazy: v5 --img-feats (512 crops)
FEATS = {}  # v5 --img-feats: the frozen stage 1 image feature extractor


def load_rgbm(path):
    """A conditioning crop as stage 1 sees it: RGB x matte (alpha), (3, 512, 512) uint8."""
    a = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32)
    return torch.from_numpy((a[..., :3] * (a[..., 3:] / 255.0)).round().astype(np.uint8)).permute(2, 0, 1)


def crop_feats(b, dev):
    """(hand, object) stage 1 DINOv3 patch maps (B, 1024, 32, 32) of the batch's two crops."""
    if "ext" not in FEATS:
        from sight_of_hand.pair.img_feats import StageOneFeats
        FEATS["ext"] = StageOneFeats(device=dev)
    with ThreadPoolExecutor(16) as ex:
        ims = [torch.stack(list(ex.map(load_rgbm, b[k]))) for k in ("imh", "imo")]
    out = []
    for im in ims:
        with torch.autocast("cuda", torch.bfloat16):
            lr, hr = FEATS["ext"](im.to(dev).float() / 255)
        out.append(lr.float())
    return tuple(out)
TENSORS = ("zh", "zo", "Rh", "Ro", "Lh", "Lo", "y", "ih", "io", "mh", "mo", "fh", "fo",
           "pih", "pnh", "pvh", "pio", "pno", "pvo")
PTS = ("pih", "pnh", "pvh", "pio", "pno", "pvo")  # v5: decoded surface points (idx, normal, valid) per part


def decode_points(D, dec, dev, n_pts, tag, cache, bs=32):
    """v5: decode every pair's two latents (frozen ss decoder) to n_pts surface points with normals; cached per split
    in <cache>/<tag>.pt (keys checked)."""
    f = Path(cache) / f"{tag}.pt"
    if f.exists():
        c = torch.load(f, weights_only=False)
        pos = {k: i for i, k in enumerate(c["keys"])}
        if all(k in pos for k in D["keys"]):
            ii = torch.tensor([pos[k] for k in D["keys"]], dtype=torch.long)
            D.update({k: c[k][ii] for k in PTS})
            print(f"[{tag}] points from cache ({len(ii)} of {len(pos)})", flush=True)
            return
    from sight_of_hand.pair.ss_decoder import surface_points
    t0, acc = time.time(), {k: [] for k in PTS}
    gen = torch.Generator(device=dev).manual_seed(0)
    for s in range(0, len(D["keys"]), bs):
        for part, zk in (("h", "zh"), ("o", "zo")):
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                lg = dec(D[zk][s:s + bs].to(dev).float())
            i, n, v = surface_points(lg.float(), n_pts, gen)
            acc["pi" + part].append(i.cpu()); acc["pn" + part].append(n.cpu()); acc["pv" + part].append(v.cpu())
    D.update({k: torch.cat(v) for k, v in acc.items()})
    nv = D["pvh"].sum(1).float(), D["pvo"].sum(1).float()
    print(f"[{tag}] decoded {len(D['keys'])} pairs in {time.time() - t0:.0f}s; points kept hand med {nv[0].median():.0f}"
          f" obj med {nv[1].median():.0f}; empty hand {(nv[0] == 0).sum().item()} obj {(nv[1] == 0).sum().item()}",
          flush=True)
    Path(cache).mkdir(parents=True, exist_ok=True)
    torch.save({"keys": D["keys"], **{k: D[k] for k in PTS}}, f)


def load_crop(root, split, key, size, g):
    """A part's conditioning crop (renders_cond/<key>/view00.png: full unmasked RGB + mask in alpha; transforms.json
    FoV) -> RGB (3, size, size) uint8, mask fraction per patch (g, g) uint8, horizontal FoV."""
    d = Path(root) / split / "renders_cond" / key
    im = Image.open(d / "view00.png").convert("RGBA")
    rgb = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)).transpose(2, 0, 1)
    a = np.asarray(im)[..., 3].astype(np.float32)
    s = a.shape[0] // g
    m = a[:s * g, :s * g].reshape(g, s, g, s).mean((1, 3))
    fov = json.load(open(d / "transforms.json"))["camera_angle_x"]
    return rgb, m.astype(np.uint8), float(fov)


def load_split(hand_root, obj_root, split, geo_h, geo_o, limit=0, tag=""):
    kh, ko = lat_keys(hand_root, split), lat_keys(obj_root, split)
    keys = sorted(k for k in kh if k in ko and k in geo_h and k in geo_o)
    if IMG["size"] or IMG["lazy"]:
        keys = [k for k in keys if (Path(hand_root) / split / "renders_cond" / k / "view00.png").exists()
                and (Path(obj_root) / split / "renders_cond" / k / "view00.png").exists()]
    if limit:
        keys = keys[:limit]
    print(f"{tag}{split}: hand {len(kh)} obj {len(ko)} latents, {len(keys)} pairs with both crops' records", flush=True)

    def one(k):
        return (np.load(kh[k])["z"].astype(np.float16), np.load(ko[k])["z"].astype(np.float16))

    with ThreadPoolExecutor(16) as ex:
        zs = list(ex.map(one, keys))
    zh = torch.from_numpy(np.stack([z[0] for z in zs]))
    zo = torch.from_numpy(np.stack([z[1] for z in zs]))
    Rh = torch.from_numpy(np.stack([geo_h[k][0] for k in keys]))
    Ro = torch.from_numpy(np.stack([geo_o[k][0] for k in keys]))
    Lh = torch.tensor([geo_h[k][2] for k in keys])
    Lo = torch.tensor([geo_o[k][2] for k in keys])
    y = torch.tensor([math.log(geo_o[k][1] / geo_h[k][1]) for k in keys])
    out = {"keys": keys, "zh": zh, "zo": zo, "Rh": Rh, "Ro": Ro, "Lh": Lh, "Lo": Lo, "y": y}
    if IMG["lazy"]:
        out["imh"] = [str(Path(hand_root) / split / "renders_cond" / k / "view00.png") for k in keys]
        out["imo"] = [str(Path(obj_root) / split / "renders_cond" / k / "view00.png") for k in keys]
    if IMG["size"]:
        S, g = IMG["size"], IMG["size"] // 14
        for tag2, root in (("h", hand_root), ("o", obj_root)):
            with ThreadPoolExecutor(16) as ex:
                cs = list(ex.map(lambda k: load_crop(root, split, k, S, g), keys))
            out["i" + tag2] = torch.from_numpy(np.stack([c[0] for c in cs]))
            out["m" + tag2] = torch.from_numpy(np.stack([c[1] for c in cs]))
            out["f" + tag2] = torch.tensor([c[2] for c in cs])
        print(f"{tag}{split}: images {tuple(out['ih'].shape)}", flush=True)
    return out


def sampled_split(D, sdir, split, tag=""):
    """The pairs of D that have sampled latents (sample_latents.py: <sdir>/<split>/<key>.npz z_h, z_o), with those in
    place of the encoded ones; geometry and target unchanged."""
    d = Path(sdir) / split
    have = {p.stem for p in d.glob("*.npz")} if d.exists() else set()
    idx = [i for i, k in enumerate(D["keys"]) if k in have]
    print(f"{tag}{split}: {len(idx)} of {len(D['keys'])} pairs with sampled latents", flush=True)
    if not idx:
        return None
    ii = torch.tensor(idx)
    out = {k: D[k][ii] for k in TENSORS if k in D and k not in ("zh", "zo")}
    out["keys"] = [D["keys"][i] for i in idx]
    for k in ("imh", "imo"):
        if k in D:
            out[k] = [D[k][i] for i in idx]

    def one(k):  # read and close (an open NpzFile per pair runs out of file handles)
        with np.load(d / f"{k}.npz") as z:
            return z["z_h"].astype(np.float16), z["z_o"].astype(np.float16)

    with ThreadPoolExecutor(16) as ex:
        zs = list(ex.map(one, out["keys"]))
    out["zh"] = torch.from_numpy(np.stack([z[0] for z in zs]))
    out["zo"] = torch.from_numpy(np.stack([z[1] for z in zs]))
    return out


def cat_splits(Ds):
    out = {k: torch.cat([D[k] for D in Ds]) for k in TENSORS if k in Ds[0]}
    out["keys"] = [k for D in Ds for k in D["keys"]]
    for k in ("imh", "imo"):
        if k in Ds[0]:
            out[k] = [p for D in Ds for p in D[k]]
    return out


def batch_of(D, idx, dev):
    b = {k: D[k][idx].to(dev, non_blocking=True) for k in TENSORS if k in D}
    for k in ("imh", "imo"):
        if k in D:
            b[k] = [D[k][int(i)] for i in idx]
    return b


def v3_call(model, b, zh, zo, init=None, loops=6):
    if hasattr(model, "pts_in"):
        img = crop_feats(b, zh.device) if hasattr(model, "img_in") else None
        return model(zh, zo, b["Rh"], b["Lh"], b["Ro"], b["Lo"], pts=tuple(b[k] for k in PTS), init=init,
                     loops=loops, return_all=True, img=img)
    return model(zh, zo, b["Rh"], b["Lh"], b["Ro"], b["Lo"], *(b.get(k) for k in ("ih", "io", "mh", "mo", "fh", "fo")),
                 init=init, loops=loops, return_all=True)


def gap_stats(o, thr):
    """v6 per-batch: gap MAE, point contact counts (geometric posterior contact > 0.5 vs label < thr; hand points),
    frame touch score (max hand-point contact) and the sweep-only estimate."""
    v, lab, m = o["val"], o["lab"], o["gm"]
    n = v.shape[1] // 2
    vh, ch, th = v[:, :n], o["contact"][:, :n] > 0.5, lab[:, :n] < thr
    return {"ae": ((m - lab).abs() * v).sum().item(), "nv": v.sum().item(),
            "tp": (ch & th & vh).sum().item(), "fp": (ch & ~th & vh).sum().item(), "fn": (~ch & th & vh).sum().item(),
            "touch": o["contact"][:, :n].masked_fill(~vh, 0).amax(1).cpu(),
            "touch_pred": o["contact_pred"][:, :n].masked_fill(~vh, 0).amax(1).cpu(),
            "min_lab": lab[:, :n].masked_fill(~vh, 1e3).amin(1).cpu(), "mu_s": o["mu_s"].cpu()}


def gap_summary(gx, y):
    S = lambda k: sum(g[k] for g in gx)  # noqa: E731
    C = lambda k: torch.cat([g[k] for g in gx])  # noqa: E731
    tp, fp, fn = S("tp"), S("fp"), S("fn")
    out = {"gap_mae": S("ae") / max(S("nv"), 1), "contact_f1": 2 * tp / max(2 * tp + fp + fn, 1),
           "sweep_med": float(((C("mu_s") - y).exp() - 1).abs().median() * 100)}
    t, ml = C("touch"), C("min_lab")
    touch, hover = t[ml < 0.5], t[ml > 2.0]  # true touch: some hand point within ~3 mm; hover: none within ~12 mm
    if len(touch) and len(hover):
        out["touch_auroc"] = float((touch[:, None] > hover[None]).float().mean()
                                   + 0.5 * (touch[:, None] == hover[None]).float().mean())
    return out




@torch.no_grad()
def evaluate(model, D, dev, y_ref, bs=32, loops=8):
    model.eval()
    mus, lss, mu0s, per, gx = [], [], [], [], []
    for s in range(0, len(D["y"]), bs):
        b = batch_of(D, torch.arange(s, min(s + bs, len(D["y"]))), dev)
        with torch.autocast(dev if isinstance(dev, str) else "cuda", torch.bfloat16):
            if hasattr(model, "gap_out"):
                o = model(b["zh"].float(), b["zo"].float(), b["Rh"], b["Lh"], b["Ro"], b["Lo"],
                          pts=tuple(b[k] for k in PTS), y=b["y"], return_all=True)
                gx.append(gap_stats(o, model.thr))
            elif hasattr(model, "loop_block") or hasattr(model, "img_blk") or hasattr(model, "fine_cross"):
                o = v3_call(model, b, b["zh"].float(), b["zo"].float(), loops=loops)
                per.append(torch.stack(o["mus"], 1).cpu())
            else:
                o = model(b["zh"].float(), b["zo"].float(), b["Rh"], b["Lh"], b["Ro"], b["Lo"], return_all=True) \
                    if hasattr(model, "cross") else None
            mu, ls = (o["mu"], o["ls"]) if o else model(b["zh"].float(), b["zo"].float(), b["Rh"], b["Lh"], b["Ro"],
                                                        b["Lo"])
        mus.append(mu.cpu())
        lss.append(ls.cpu())
        mu0s.append((o["mu0"] if o else mu).cpu())
    model.train()
    mu, ls, y, mu0 = torch.cat(mus), torch.cat(lss), D["y"], torch.cat(mu0s)
    pct = lambda d: (d.exp() - 1).abs() * 100  # noqa: E731  |rho_hat / rho - 1| in percent
    e, e1, em = pct(mu - y), pct(-y), pct(y_ref - y)
    return {"err_med": float(e.median()), "err_p90": float(e.quantile(0.9)), "within1": float((e < 1).float().mean()),
            "within2": float((e < 2).float().mean()), "naive_med": float(e1.median()), "naive_p90": float(e1.quantile(0.9)),
            "trainmed_med": float(em.median()), "calib68": float(((mu - y).abs() < ls.exp()).float().mean()),
            "nll": float(nll(mu, ls, y)), "coarse_med": float(pct(mu0 - y).median()),
            **({f"loop{t + 1}_med": float(pct(m - y).median()) for t, m in enumerate(torch.cat(per).unbind(1))}
               if per else {}), **(gap_summary(gx, y) if gx else {})}, mu, ls


def parabola(logits, lr):
    """Sub-candidate peak: vertex of the parabola through the top score and its two neighbours (stereo-style)."""
    K = logits.shape[1]
    i = logits.argmax(1).clamp(1, K - 2)
    g = lambda j: logits.gather(1, j[:, None])[:, 0]  # noqa: E731
    a, b, c = g(i - 1), g(i), g(i + 1)
    den = a - 2 * b + c
    off = torch.where(den < -1e-6, 0.5 * (a - c) / den, torch.zeros_like(den)).clamp(-1, 1)
    step = lr[:, 1] - lr[:, 0]
    return lr.gather(1, i[:, None])[:, 0] + off * step


@torch.no_grad()
def eval_variants(model, D, dev, bs=16):
    """Test-time variants of the v2 sweep on a trained checkpoint (no retraining): finer candidate spacing, a parabola
    peak fit, a second fine pass, and iterating the sweep re-centred on its own answer (same or shrinking window).
    Returns {variant: mu (N,)}."""
    model.eval()
    K0, h0 = model.K, model.half
    out = {}

    def sweep(b, center, K, half):
        model.K, model.half = K, half
        with torch.autocast("cuda", torch.bfloat16):
            o = model(b["zh"].float(), b["zo"].float(), b["Rh"], b["Lh"], b["Ro"], b["Lo"], center=center,
                      return_all=True)
        model.K, model.half = K0, h0
        return o

    for s in range(0, len(D["y"]), bs):
        b = batch_of(D, torch.arange(s, min(s + bs, len(D["y"]))), dev)
        r = {}
        o = sweep(b, None, K0, h0)
        r["base"], r["coarse"] = o["mu"], o["mu0"]
        r["base_parabola"] = parabola(o["logits"], o["lr"])
        r["dense151"] = sweep(b, o["mu0"], 151, h0)["mu"]
        f = sweep(b, o["mu"], 31, 0.03)
        r["fine2pass"], r["fine2pass_parabola"] = f["mu"], parabola(f["logits"], f["lr"])
        mu = o["mu"]
        for it in range(1, 6):  # same window, re-centred on the previous answer
            mu = sweep(b, mu, K0, h0)["mu"]
            if it in (1, 2, 5):
                r[f"iter_same_{it + 1}"] = mu
        mu = o["mu"]
        for it, h in enumerate((0.06, 0.03, 0.015), 2):  # shrinking window
            mu = sweep(b, mu, 31, h)["mu"]
            r[f"iter_shrink_{it}"] = mu
        for k, v in r.items():
            out.setdefault(k, []).append(v.float().cpu())
    model.train()
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-root", required=True, help="comma-separated, one per source")
    ap.add_argument("--obj-root", required=True)
    ap.add_argument("--hand-geo", required=True, help="glob of the hand encoding's crop_geo_*.parquet (comma-separated)")
    ap.add_argument("--obj-geo", required=True)
    ap.add_argument("--names", default="", help="comma-separated source names (val metrics per source)")
    ap.add_argument("--weights", default="", help="comma-separated sampling weights per source (default: by size)")
    ap.add_argument("--select", default="", help="comma-separated sources whose mean val err_med picks the best "
                    "checkpoint (default: all); sampled-latent sources are named <name>_s")
    ap.add_argument("--sampled", default="", help="comma-separated per source: sample_latents.py output dir (or empty); "
                    "its pairs become an extra train / val source <name>_s")
    ap.add_argument("--sampled-weight", type=float, default=1.0,
                    help="sampling weight of each <name>_s train source relative to its size-based default")
    ap.add_argument("--eval-variants", action="store_true", help="with --eval-only: also score test-time sweep variants")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--noise-max", type=float, default=0.3)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--arch", default="v1", choices=["v1", "v2", "v3", "v3b", "v4", "v5", "v6"],
                    help="v2: plane-sweep cross-attention head; v3: looped refinement that also reads the crop images")
    ap.add_argument("--fine-k", type=int, default=33, help="v4: fine-sweep candidates")
    ap.add_argument("--fine-half", type=float, default=0.04, help="v4: first fine window half-width, halved each loop")
    ap.add_argument("--fine-sel", type=int, default=384, help="v4 / v5: contact-zone fine tokens kept per part")
    ap.add_argument("--gap-pts", type=int, default=384, help="v6: surface points per part in the gap head")
    ap.add_argument("--gap-cap", type=float, default=4.0, help="v6: gap clip, in 100 x hand-depth units")
    ap.add_argument("--contact-thr", type=float, default=1.0, help="v6: contact threshold, same units")
    ap.add_argument("--gap-w", type=float, default=1.0, help="v6: weight of the per-point gap NLL")
    ap.add_argument("--n-pts", type=int, default=4096, help="v5: decoded surface points kept per part")
    ap.add_argument("--points-cache", default="/workspace/pts_cache", help="v5: decoded-point cache directory")
    ap.add_argument("--decoder", default="/workspace/ss_dec.safetensors", help="v5: ss decoder weights (downloaded)")
    ap.add_argument("--decode-only", action="store_true", help="v5: decode + cache the points, then exit")
    ap.add_argument("--img-feats", action="store_true", help="v5: pixel-aligned stage 1 image features (its DINOv3 "
                    "patch map at 512 on the conditioning crops) per surface point; needs the crops (job IMAGES=1)")
    ap.add_argument("--sweep-k-loc", type=int, default=15, help="v3b: candidates per later loop")
    ap.add_argument("--sweep-half-loc", type=float, default=0.04, help="v3b: loop-1 window half-width, halved each loop")
    ap.add_argument("--init-from", help="warm start: load this checkpoint's weights where names and shapes match")
    ap.add_argument("--img-size", type=int, default=224, help="v3: crop image size fed to the frozen DINOv2 (x14)")
    ap.add_argument("--loops-min", type=int, default=2, help="v3 training: loops per step drawn from [min, max]")
    ap.add_argument("--loops-max", type=int, default=6)
    ap.add_argument("--loops-eval", type=int, default=8)
    ap.add_argument("--loop-gamma", type=float, default=0.8, help="v3: loss weight gamma^(T-t) on loop t")
    ap.add_argument("--loop-step", type=float, default=0.1, help="v3: max log-rho correction per loop")
    ap.add_argument("--init-half", type=float, default=0.08,
                    help="v3 training: perturbed starts y + U(+-init_half) for --center-gt-p of the batches")
    ap.add_argument("--depth-self", type=int, default=2)
    ap.add_argument("--depth-joint", type=int, default=2)
    ap.add_argument("--depth-cross", type=int, default=2)
    ap.add_argument("--sweep-k", type=int, default=31)
    ap.add_argument("--sweep-half", type=float, default=0.15, help="sweep half-width in log rho")
    ap.add_argument("--center-gt-p", type=float, default=0.5,
                    help="v2 training: share of batches whose sweep is centred near the target (else on the coarse mu0)")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", help="score this checkpoint on every val source, write <out>/eval.json and "
                    "val_pred.parquet, and exit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck_args = torch.load(a.eval_only, map_location="cpu", weights_only=False)["args"] if a.eval_only else {}
    if (a.arch == "v5" and a.img_feats) or ck_args.get("img_feats"):
        IMG["lazy"] = True
    if a.arch in ("v3", "v3b") or (a.eval_only and torch.load(a.eval_only, map_location="cpu", weights_only=False)
                                   ["args"].get("arch") in ("v3", "v3b")):
        IMG["size"] = a.img_size
    srcs = list(zip(*(x.split(",") for x in (a.hand_root, a.obj_root, a.hand_geo, a.obj_geo))))
    names = a.names.split(",") if a.names else [f"s{i}" for i in range(len(srcs))]
    trs, vas = [], {}
    for nm, (hr, orr, hg, og) in zip(names, srcs):
        geo_h, geo_o = geo_table(hg), geo_table(og)
        trs.append(load_split(hr, orr, "train", geo_h, geo_o, a.limit, f"[{nm}] "))
        vas[nm] = load_split(hr, orr, "val", geo_h, geo_o, a.limit // 5 if a.limit else 0, f"[{nm}] ")
        trs[-1]["tag"], vas[nm]["tag"] = f"{nm}_train", f"{nm}_val"
    wmul = [1.0] * len(trs)
    sdirs = a.sampled.split(",") if a.sampled else []
    for nm, sd in zip(list(names), sdirs):
        if not sd:
            continue
        i = names.index(nm)
        st, sv = sampled_split(trs[i], sd, "train", f"[{nm}_s] "), sampled_split(vas[nm], sd, "val", f"[{nm}_s] ")
        if st is not None:
            st["tag"] = f"{nm}_s_train"
            trs.append(st)
            wmul.append(a.sampled_weight)
        if sv is not None:
            sv["tag"] = f"{nm}_s_val"
            vas[f"{nm}_s"] = sv
    arch_ev = a.arch if not a.eval_only else torch.load(a.eval_only, map_location="cpu", weights_only=False)["args"].get("arch")
    if arch_ev in ("v5", "v6"):
        from sight_of_hand.pair.ss_decoder import SSDecoder
        dec = SSDecoder.load(a.decoder).to(dev)
        for D in trs + list(vas.values()):
            decode_points(D, dec, dev, a.n_pts, D["tag"], a.points_cache)
        del dec
        torch.cuda.empty_cache()
        if a.decode_only:
            return
    sizes = torch.tensor([float(len(t["y"])) for t in trs]) * torch.tensor(wmul)
    w = torch.tensor([float(x) for x in a.weights.split(",")]) if a.weights else sizes
    p_row = torch.cat([torch.full((len(t["y"]),), float(wi) / len(t["y"])) for t, wi in zip(trs, w)])
    tr = cat_splits(trs)
    y_ref = float(tr["y"].median())
    print(f"log rho train: median {y_ref:.4f} sd {float(tr['y'].std()):.4f}; "
          + "; ".join(f"{nm} val n {len(v['y'])} sd {float(v['y'].std()):.4f}" for nm, v in vas.items()), flush=True)
    if a.eval_only:
        ck = torch.load(a.eval_only, map_location=dev, weights_only=False)
        model = build_head(ck["args"]).to(dev)
        model.load_state_dict(ck["model"])
        m, preds = {"checkpoint": a.eval_only}, []
        for nm, va in vas.items():
            mv, mu_v, ls_v = evaluate(model, va, dev, y_ref, loops=a.loops_eval)
            m.update({f"{nm}/{k}": v for k, v in mv.items()})
            df = pd.DataFrame({"source": nm, "key": va["keys"], "y": va["y"].numpy(), "mu": mu_v.numpy(),
                               "log_sigma": ls_v.numpy()})
            if a.eval_variants and hasattr(model, "cross") and not hasattr(model, "img_blk") and not hasattr(model, "fine_cross") \
                    and not hasattr(model, "pts_in"):
                for k, v in eval_variants(model, va, dev).items():
                    df[f"mu_{k}"] = v.numpy()
                    e = ((v - va["y"]).exp() - 1).abs() * 100
                    m[f"{nm}/var_{k}_med"], m[f"{nm}/var_{k}_p90"] = float(e.median()), float(e.quantile(0.9))
            preds.append(df)
        print("eval " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
        json.dump(m, open(out / "eval.json", "w"), indent=1)
        pd.concat(preds).to_parquet(out / "val_pred.parquet")
        return
    model = build_head(vars(a)).to(dev)
    if a.init_from:
        sd, own = torch.load(a.init_from, map_location=dev, weights_only=False)["model"], model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep, strict=False)
        print(f"warm start from {a.init_from}: {len(keep)} tensors loaded, new: "
              f"{sorted({k.split('.')[0] for k in own if k not in keep})}", flush=True)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, a.warmup)) * 0.5 *
                                              (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    log = open(out / "log.jsonl", "a")
    t0, best = time.time(), None
    run = []
    for step in range(1, a.steps + 1):
        b = batch_of(tr, torch.multinomial(p_row, a.batch, replacement=True), dev)
        zh, zo = b["zh"].float(), b["zo"].float()
        th = torch.rand(a.batch, 1, 1, 1, 1, device=dev) * a.noise_max
        to = torch.rand(a.batch, 1, 1, 1, 1, device=dev) * a.noise_max
        zh = (1 - th) * zh + th * torch.randn_like(zh)
        zo = (1 - to) * zo + to * torch.randn_like(zo)
        with torch.autocast(dev if isinstance(dev, str) else "cuda", torch.bfloat16):
            if a.arch == "v2":
                c = None
                if torch.rand(()) < a.center_gt_p:
                    c = b["y"] + (torch.rand_like(b["y"]) * 2 - 1) * 0.8 * a.sweep_half
                o = model(zh, zo, b["Rh"], b["Lh"], b["Ro"], b["Lo"], center=c, return_all=True)
                mu, ls = o["mu"], o["ls"]
            elif a.arch == "v6":
                init = None
                if torch.rand(()) < a.center_gt_p:
                    init = b["y"] + (torch.rand_like(b["y"]) * 2 - 1) * 0.8 * a.sweep_half
                o = model(zh, zo, b["Rh"], b["Lh"], b["Ro"], b["Lo"], pts=tuple(b[k] for k in PTS), init=init,
                          y=b["y"], return_all=True)
                mu, ls = o["mu"], o["ls"]
            elif a.arch in ("v3b", "v4", "v5"):
                init = None
                if torch.rand(()) < a.center_gt_p:
                    init = b["y"] + (torch.rand_like(b["y"]) * 2 - 1) * 0.8 * a.sweep_half
                T = int(torch.randint(a.loops_min, a.loops_max + 1, ()))
                o = v3_call(model, b, zh, zo, init=init, loops=T)
                mu, ls = o["mu"], o["ls"]
            elif a.arch == "v3":
                init = None
                if torch.rand(()) < a.center_gt_p:
                    init = b["y"] + (torch.rand_like(b["y"]) * 2 - 1) * a.init_half
                T = int(torch.randint(a.loops_min, a.loops_max + 1, ()))
                o = v3_call(model, b, zh, zo, init=init, loops=T)
                mu, ls = o["mu"], o["ls"]
            else:
                mu, ls = model(zh, zo, b["Rh"], b["Lh"], b["Ro"], b["Lo"])
        if a.arch == "v2":
            ce = sweep_ce(o["logits"], o["lr"], b["y"])
            loss = (nll(o["mu0"], o["ls0"], b["y"]) + ce + nll(mu, ls, b["y"]) if step > a.warmup
                    else ((o["mu0"] - b["y"]) ** 2).mean() * 100 + ce)
        elif a.arch == "v6":
            c0 = nll(o["mu0"], o["ls0"], b["y"]) if step > a.warmup else ((o["mu0"] - b["y"]) ** 2).mean() * 100
            loss = (c0 + sweep_ce(o["logits"], o["lr"], b["y"]) + nll(o["mu_s"], o["ls_s"], b["y"])
                    + sweep_ce(o["lg"], o["lr"], b["y"]) + nll(mu, ls, b["y"]) + a.gap_w * gap_nll(o))
        elif a.arch in ("v3b", "v4", "v5"):
            L = o["loops"]
            T = len(L)
            terms = [sweep_ce(l_["logits"], l_["lr"], b["y"]) + (nll(l_["mu"], l_["ls"], b["y"]) if step > a.warmup
                                                                 else 0.0) for l_ in L]
            wt = [1.0] + [a.loop_gamma ** (T - 1 - t) for t in range(1, T)]
            c0 = nll(o["mu0"], o["ls0"], b["y"]) if step > a.warmup else ((o["mu0"] - b["y"]) ** 2).mean() * 100
            loss = c0 + sum(w_ * t_ for w_, t_ in zip(wt, terms)) / sum(wt)
        elif a.arch == "v3":
            T = len(o["mus"])
            wt = [a.loop_gamma ** (T - 1 - t) for t in range(T)]
            if step > a.warmup:
                lt = sum(w_ * nll(m_, l_, b["y"]) for w_, m_, l_ in zip(wt, o["mus"], o["lss"])) / sum(wt)
                loss = nll(o["mu0"], o["ls0"], b["y"]) + lt
            else:
                lt = sum(w_ * ((m_ - b["y"]) ** 2).mean() for w_, m_ in zip(wt, o["mus"])) / sum(wt)
                loss = (((o["mu0"] - b["y"]) ** 2).mean() + lt) * 100
        else:
            loss = nll(mu, ls, b["y"]) if step > a.warmup else ((mu - b["y"]) ** 2).mean() * 100
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(float((mu.detach() - b["y"]).abs().median()))
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} train |dlog rho| med {np.median(run):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            run = []
        if step % a.val_every == 0 or step == a.steps:
            m, preds = {"step": step}, []
            for nm, va in vas.items():
                mv, mu_v, ls_v = evaluate(model, va, dev, y_ref, loops=a.loops_eval)
                m.update({f"{nm}/{k}": v for k, v in mv.items()})
                preds.append(pd.DataFrame({"source": nm, "key": va["keys"], "y": va["y"].numpy(), "mu": mu_v.numpy(),
                                           "log_sigma": ls_v.numpy()}))
            sel_names = [nm for nm in (a.select.split(",") if a.select else vas) if nm in vas] or list(vas)
            sel = float(np.mean([m[f"{nm}/err_med"] for nm in sel_names]))
            m["select"] = sel
            print("val " + json.dumps({k: round(v, 4) for k, v in m.items()}), flush=True)
            log.write(json.dumps(m) + "\n")
            log.flush()
            if best is None or sel < best:
                best = sel
                torch.save({"model": model.state_dict(), "args": vars(a), "val": m}, out / "rho_head.pt")
                pd.concat(preds).to_parquet(out / "val_pred.parquet")
    torch.save({"model": model.state_dict(), "args": vars(a), "val": m}, out / "rho_head_last.pt")


if __name__ == "__main__":
    main()
