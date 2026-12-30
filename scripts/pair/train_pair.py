"""Paired Pixal3D stage 1 training (spec "Paired Pixal3D hand-object flow (stage 1)", section Training). GPU; run from a
Pixal3D checkout (PX).

Model   Pixal3D ss64 DiT, released weights frozen; gated LoRA (sight_of_hand.pair.gated_lora) with a hand slot
        (--init-hand-lora: C1 hand or its box-crop retrain) and an object slot (--init-obj-lora: C1-box), or both
        from scratch (omit them: zero LoRA, use --lr-adapter 1e-3 as for single-part scratch training); a zero-init
        part embedding on the timestep embedding; exchange every --every-th block (sight_of_hand.pair.exchange).
Data    one pair per frame: the hand box-crop encoding (--hand-data) and the object box-crop encoding (--obj-data),
        joined by key; crop geometry per part (--hand-geo, --obj-geo: crop records), boxes (--meta: box_hand,
        box_obj) for the overlap gate, optional per-token amodal channels (--amodal-dir: <key>.npz with hand, obj).
        Batch rows are pairs [hand, obj, hand, obj, ...]; --batch counts pairs.
Step    one t per pair (logitNormal(1, 1)), independent noise per part; CFG drop per pair (images and exchange
        together, p_uncond); exchange gate = inside partner cube * (not dropped) * (random keep, 1 - --p-xoff)
        * (dilated boxes overlap, unless --no-box-gate) * amodal gate; loss = hand velocity MSE + object velocity MSE.
Optim   AdamW groups: adapters (--lr-adapter) and new parts (--lr-new: exchange, part embedding, amodal gate), no weight
        decay, --warmup steps linear then cosine to 0, grad-norm clip 1.0 per group; --freeze-adapters N keeps the
        adapters at lr 0 for the first N steps.
Watch   per-part loss by noise bin (bin_i/mse_hand, bin_i/mse_obj); every --val-every steps a held-out velocity MSE on
        --val-* frames at fixed t (0.2, 0.5, 0.8), exchange on and off.
Saves   trainable tensors only (adapters + pair_*); pair_final_{raw,ema<r>}.pt and the two slots as single-part LoRAs.

    python train_pair.py --hand-data /workspace/ch --obj-data /workspace/co --hand-geo 'hand_geo_*.parquet' \\
        --obj-geo obj_geo_train.parquet --meta meta_train.parquet --init-hand-lora h.pt --init-obj-lora o.pt --out out/
"""
import argparse
import copy
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.pair import HAND, OBJ  # noqa: E402
from sight_of_hand.pair import exchange as X  # noqa: E402
from sight_of_hand.pair import gated_lora as GL  # noqa: E402
from sight_of_hand.pair import img_xattn as IX  # noqa: E402

SS_ENC = "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
SS_DEC = "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
SS_DIR, C64_DIR = "ss_latents/ss_enc_conv3d_16l8_fp16_64_view", "shape_latents/shape_enc_next_dc_f16c32_fp16_1024_view"


def jitter_eps(n, a, generator=None):
    """Per-pair log rho error for --rho-jitter training: N(0, sd) with a heavier N(0, tail_sd) share, or draws from an
    empirical residual pool (--rho-jitter-pool), times --rho-jitter-scale; a --rho-jitter-p0 share stays exact."""
    if a._pool is not None:
        eps = a._pool[torch.randint(len(a._pool), (n,), generator=generator)] * a.rho_jitter_scale
    else:
        eps = torch.randn(n, generator=generator) * a.rho_jitter
        tail = torch.rand(n, generator=generator) < a.rho_jitter_tail_p
        eps[tail] = torch.randn(int(tail.sum()), generator=generator) * a.rho_jitter_tail_sd
    eps[torch.rand(n, generator=generator) < a.rho_jitter_p0] = 0.0
    return eps


@torch.no_grad()
def jitter_batch(a, x_0, pr, eps):
    """Object depth error eps (per pair): its crop moves to r e^eps; the target becomes the GT occupancy seen from that
    crop (decoded from the stored stage 1 latent, rescaled about the camera centre, re-encoded)."""
    j = eps != 0
    if not j.any():
        return x_0, pr
    dev = x_0.device
    s_ = torch.exp(-eps[j])
    with torch.no_grad():  # the object's 64^3 occupancy, decoded from its stored stage 1 target
        occ = (a._ss_dec(x_0[1::2][j].float()) > 0)[:, 0].to(torch.uint8)
        o = rescale_occ(occ, s_, pr["L"][1::2][j].float().to(dev))
        z = a._ss_enc(o[:, None], sample_posterior=False).to(x_0.dtype)
    x_0 = x_0.clone()
    x_0[1::2][j] = z
    pr = dict(pr)
    r = pr["r"].clone().float()
    r[1::2] = r[1::2] * torch.exp(eps).to(r.device)
    pr["r"] = r
    return x_0, pr


def ghost_eps(n, a, generator=None):
    """--ghost-sigma training: per pair, the blur width sigma ~ log-uniform [ghost_sigma_min, ghost_sigma_max] (the
    range of the coarse head's calibrated uncertainty, touch to hover) and the object's log-depth error drawn from
    it, eps = sigma z, z ~ N(0, 1) with a --rho-jitter-tail-p share at 3 z (the head's heavy tail)."""
    lo, hi = math.log(a.ghost_sigma_min), math.log(a.ghost_sigma_max)
    sig = torch.exp(lo + (hi - lo) * torch.rand(n, generator=generator))
    z = torch.randn(n, generator=generator)
    tail = torch.rand(n, generator=generator) < a.rho_jitter_tail_p
    z[tail] = z[tail] * 3
    return sig, sig * z


@torch.no_grad()
def ghost_input(a, x_est, pr, sig):
    """Each part's estimate decoded to 64^3 occupancy (ss decoder); the object's blurred over log-depth N(0, sig) about
    its crop (exchange.ghost_volume), the hand's sharp; packed (exchange.pack_occ). Returns set_ghost's arguments. The
    target sits at the true placement inside the crop (jitter_batch), so the network learns where in the blur the
    object is."""
    occ = (a._ss_dec(x_est.float()) > 0)[:, 0]
    g = occ.float()
    sg = sig.to(occ.device).float()
    g[1::2] = X.ghost_volume(occ[1::2], pr["L"][1::2].to(occ.device), sg)
    sigma = torch.zeros(occ.shape[0], device=occ.device)
    sigma[1::2] = sg
    grid, _ = X.pair_grids(pr["R"].float().to(occ.device), pr["r"].float().to(occ.device),
                           pr["L"].float().to(occ.device))  # after jitter_batch: the object's crop at r e^eps
    return X.pack_occ(g), sigma, grid


def rescale_occ(occ, s, L):
    """occ (P,D,D,D) occupancy in a crop's grid (index i,j,k <-> grid axes 0,1,2); the same points seen from the crop
    placed at depth r / s (s = r_true / r_used): normalized crop coordinates q -> s q, a scaling about the camera centre.
    Target cell g' takes the source cell g = (g'_x / s, g'_y / s, (1 - (1 - g'_z L) / s) / L), nearest neighbour."""
    P, D = occ.shape[0], occ.shape[-1]
    g = X.cell_centres(D, device=occ.device).view(1, D, D, D, 3).expand(P, -1, -1, -1, -1)
    s5, L5 = s.view(P, 1, 1, 1), L.view(P, 1, 1, 1)
    src = torch.stack([g[..., 0] / s5, g[..., 1] / s5, (1.0 - (1.0 - g[..., 2] * L5) / s5) / L5], -1)
    grid = torch.stack([src[..., 2], src[..., 1], src[..., 0]], -1) * 2.0  # grid_sample (x, y, z) = (k, j, i)
    return F.grid_sample(occ[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]


def occ64(root, name):
    """Dense 64^3 occupancy of an encoded sample: the 1024 shape latent's cells (the stage 1 target's source)."""
    if isinstance(root, str):
        try:
            root = json.loads(root)
        except ValueError:
            pass
    ss = root["ss_latent"] if isinstance(root, dict) else str(root)
    c = np.load(Path(ss.replace(SS_DIR, C64_DIR)) / name / "view00.npz")["coords"].astype(np.int64)
    o = np.zeros((64, 64, 64), np.uint8)
    o[c[:, 0], c[:, 1], c[:, 2]] = 1
    return torch.from_numpy(o)

PR = ("label", "R", "r", "L", "box", "amodal", "has_amodal")


def trainable(name):
    return "lora_A" in name or "lora_B" in name or "pair_" in name


def is_new(name):
    return "pair_" in name


def geo_table(patterns):
    fs = sorted({f for p in patterns for f in glob.glob(p)})
    if not fs:
        raise FileNotFoundError(f"no crop records: {patterns}")
    df = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates("key").set_index("key")
    out = {}
    for k, rec in df.iterrows():
        g = C.from_record(rec.to_dict())
        out[k] = (g["R"].astype(np.float32), np.float32(g["r"]), np.float32(g["L_n"]))
    return out


class PairDataset(torch.utils.data.Dataset):
    """Two Pixal3D view datasets (hand, object) joined by key. Item = (hand pack, object pack), each with pr_* extras;
    collate_fn flattens the pairs (hand first) and stacks."""

    def __init__(self, ds_h, ds_o, geo_h, geo_o, boxes, amodal_dir=None, with_occ=False):
        self.with_occ = with_occ
        ih = {x[1]: x for x in ds_h.instances}
        io_ = {x[1]: x for x in ds_o.instances}
        self.keys = sorted(k for k in ih if k in io_ and k in geo_h and k in geo_o and k in boxes)
        self.ds, self.inst = (ds_h, ds_o), (ih, io_)
        self.geo, self.boxes = (geo_h, geo_o), boxes
        self.amodal_dir = Path(amodal_dir) if amodal_dir else None
        self.stats = {"hand_instances": len(ih), "obj_instances": len(io_), "pairs": len(self.keys)}

    def __len__(self):
        return len(self.keys)

    def reweight(self, weights, seed=0):
        """Resample the pair keys by source (the hand instance's dataset name), sight_of_hand.b0.mix.plan."""
        from collections import defaultdict
        from sight_of_hand.b0 import mix
        groups = defaultdict(list)
        for k in self.keys:
            groups[self.inst[0][k][2]].append(k)
        self.keys, st = mix.plan(groups, weights, seed=seed)
        self.stats["pairs_mixed"] = len(self.keys)
        return st

    def _amodal(self, key):
        if self.amodal_dir is not None:
            p = self.amodal_dir / f"{key}.npz"
            if p.exists():
                z = np.load(p)
                return [torch.from_numpy(z[n].astype(np.float32) / 255.0) for n in ("hand", "obj")], 1.0
        return [torch.zeros(16 ** 3, 3)] * 2, 0.0

    def __getitem__(self, i):
        for _ in range(10):
            key = self.keys[i]
            try:
                packs = []
                am, has = self._amodal(key)
                for part, (ds, inst, geo) in enumerate(zip(self.ds, self.inst, self.geo)):
                    root, name, _ = inst[key]
                    p = ds.get_instance(root, name)
                    R, r, L = geo[key]
                    p.update(pr_label=torch.tensor(part), pr_R=torch.from_numpy(R), pr_r=torch.tensor(r),
                             pr_L=torch.tensor(L), pr_box=torch.tensor(self.boxes[key][part], dtype=torch.float32),
                             pr_amodal=am[part], pr_has_amodal=torch.tensor(has))
                    if self.with_occ:  # object only (the hand keeps its GT depth); a 1-cell stub for the hand
                        p["pr_occ"] = occ64(root, name) if part == OBJ else torch.zeros((64, 64, 64), dtype=torch.uint8)
                    p.pop("view_idx", None)
                    packs.append(p)
                return packs
            except Exception as e:  # a broken pair is replaced whole, never one half
                print(f"pair {key}: {e}", flush=True)
                i = np.random.randint(len(self))
        raise RuntimeError("10 broken pairs in a row")

    @staticmethod
    def collate_fn(batch):
        return torch.utils.data.default_collate([p for pair in batch for p in pair])


class GroupClip:
    """Grad-norm clipping per optimizer group (the trainer's grad_clip interface: call, log, state_dict)."""

    def __init__(self, groups, max_norm=1.0):
        self.groups, self.max_norm, self.last = groups, max_norm, {}

    def __call__(self, params):
        tot = 0.0
        for n, ps in self.groups.items():
            ps = [p for p in ps if p.grad is not None]
            g = float(torch.nn.utils.clip_grad_norm_(ps, self.max_norm)) if ps else 0.0
            self.last[n] = g
            tot += g * g
        return torch.tensor(math.sqrt(tot))

    def log(self):
        return {f"norm_{k}": v for k, v in self.last.items()}

    def state_dict(self):
        return {}

    def load_state_dict(self, sd):
        pass


def lr_lambda(warmup, steps, hold=0):
    def f(s):
        if s < hold:
            return 0.0
        s2 = s - hold
        w = min(1.0, (s2 + 1) / max(warmup, 1))
        return w * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
    return f


def patch_checkpoints(trainer_cls, model):
    orig = trainer_cls._master_params_to_state_dicts

    def to_sd(self, master_params):
        sds = orig(self, master_params)
        return {n: {k: v for k, v in sd.items() if trainable(k)} for n, sd in sds.items()}

    trainer_cls._master_params_to_state_dicts = to_sd
    if hasattr(trainer_cls, "_fill_denoiser_proj_linear_from_image_cond"):  # resume: our checkpoints hold only the
        orig_fill = trainer_cls._fill_denoiser_proj_linear_from_image_cond     # trainable tensors, so the stock
                                                                                # proj_linear back-fill must not run
        def fill(self, denoiser_ckpt, *args, **kw):
            if denoiser_ckpt and all(trainable(k) for k in denoiser_ckpt):
                return denoiser_ckpt
            return orig_fill(self, denoiser_ckpt, *args, **kw)

        trainer_cls._fill_denoiser_proj_linear_from_image_cond = fill
    full = model.load_state_dict

    def load(sd, strict=True):
        if sd and all(trainable(k) for k in sd):
            own = {k for k in model.state_dict() if trainable(k)}
            if own - set(sd):
                raise KeyError(f"checkpoint lacks {sorted(own - set(sd))[:5]}")
            return full(sd, strict=False)
        return full(sd, strict=strict)

    model.load_state_dict = load


def set_pair_inputs(model, pr, drop_pair, a, train=True):
    """Labels, grids and gates for one forward from the batch's pr_* tensors."""
    labels = pr["label"].long()
    assert bool((labels[0::2] == HAND).all() and (labels[1::2] == OBJ).all()), "batch rows must be [hand, obj] pairs"
    grid, inside = X.pair_grids(pr["R"].float(), pr["r"].float(), pr["L"].float())
    P = labels.shape[0] // 2
    on = ~drop_pair
    if train and a.p_xoff > 0:
        on = on & (torch.rand(P, device=labels.device) >= a.p_xoff)
    if not a.no_box_gate:
        on = on & X.boxes_overlap(pr["box"][0::2].float(), pr["box"][1::2].float(), a.box_dilate)
    gate = X.pair_gate(inside, on)
    amodal = pr["amodal"].float() if a.amodal_gate else None
    GL.set_parts(model, labels)
    X.set_exchange(model, labels, grid, gate, amodal, enabled=not a.no_exchange)
    return labels, gate


def install_losses(trainer_cls, a, model_raw):
    from easydict import EasyDict as edict
    from sight_of_hand.joint.dit_patch import drop as drop_cond

    def encode(self, cond, kw):
        cam = self._extract_camera_info(kw)
        c, _ = self.encode_image_proj(cond, camera_angle_x=cam["camera_angle_x"], distance=cam["distance"],
                                      mesh_scale=cam["mesh_scale"], transform_matrix=cam.get("transform_matrix"))
        return {"global": c["global"], "proj": c["proj"]}

    def training_losses(self, x_0, cond=None, **kw):
        pr = {k[3:]: kw.pop(k) for k in list(kw) if k.startswith("pr_")}
        c = encode(self, cond, kw)
        B, dev = x_0.shape[0], x_0.device
        P = B // 2
        pr.pop("occ", None)
        x_est = x_0  # stage 1.2: each part's latent from its own (true-depth) crop = an ideal first pass (r-free)
        if a._ss_dec is not None:  # noisy object depth: crop at r e^eps, target = the GT occupancy seen from that crop
            if a.ghost_sigma > 0:
                gsig, eps = ghost_eps(P, a)
                eps = eps.to(dev)
            else:
                eps = jitter_eps(P, a).to(dev)
            x_0, pr = jitter_batch(a, x_0, pr, eps)
            a._eps_abs = float(eps.abs().mean())
        if a.estimate:
            tau = torch.rand(B, device=dev) * a.est_noise  # imitate first-pass errors: flow-noise the estimate to tau
            x_est = (1 - tau.view(-1, 1, 1, 1, 1)) * x_est.float() + tau.view(-1, 1, 1, 1, 1) * torch.randn_like(
                x_est.float())
            X.set_estimate(model_raw, x_est)
            if a.ghost_sigma > 0:
                X.set_ghost(model_raw, *ghost_input(a, x_est, pr, gsig))
        t = self.sample_t(P).to(dev).float().repeat_interleave(2)
        noise = torch.randn_like(x_0)
        x_t = self.diffuse(x_0, t, noise=noise)
        target = self.get_v(x_0, noise, t)
        drop_pair = torch.rand(P, device=dev) < self.p_uncond
        c = drop_cond(c, drop_pair.repeat_interleave(2))
        labels, gate = set_pair_inputs(model_raw, pr, drop_pair, a, train=True)
        if a.img_xattn:  # depth-free partner-image attention: own pair dropout (p_xoff), CFG rows gate themselves off
            on_ix = (torch.rand(P, device=dev) >= a.p_xoff).float().repeat_interleave(2)
            IX.set_imgx(model_raw, IX.patch_rays(pr["R"].float(), pr["L"].float()), on_ix)
        pred = self.training_models["denoiser"](x_t, t * 1000, c)
        err = (pred.float() - target.float()).pow(2).flatten(1).mean(1)
        terms = edict()
        terms["mse_hand"] = err[labels == HAND].mean()
        terms["mse_obj"] = err[labels == OBJ].mean()
        terms["loss"] = terms["mse_hand"] + terms["mse_obj"]
        terms["exchange_on"] = (gate.amax(1) > 0).float().mean().detach()
        terms["inside_frac"] = gate.mean().detach()
        if a._ss_dec is not None:
            terms["rho_eps_abs"] = torch.tensor(a._eps_abs, device=dev)
        if not a._checked:
            a._checked = True
            named = [(n_, p_) for n_, p_ in model_raw.named_parameters() if p_.requires_grad]
            gr = torch.autograd.grad(terms["loss"], [p_ for _, p_ in named], retain_graph=True, allow_unused=True)
            miss = [n_ for (n_, _), g_ in zip(named, gr) if g_ is None]
            print(f"[grad check] {len(miss)} of {len(named)} trainable tensors outside the loss graph: {miss[:8]}",
                  flush=True)
            a._unused = [p_ for (n_, p_), g_ in zip(named, gr) if g_ is None]
        if a._unused:  # zero-gate pairs can leave the exchange out of a batch's graph; keep every grad defined
            terms["loss"] = terms["loss"] + 0.0 * sum(p_.sum() for p_ in a._unused)
        tb = np.clip((t.detach().cpu().numpy() * 10).astype(int), 0, 9)
        e = err.detach().cpu().numpy()
        lab = labels.cpu().numpy()
        for i in range(10):
            sel = tb == i
            if sel.any():
                terms[f"bin_{i}"] = {f"mse_{n}": float(e[sel & (lab == p)].mean())
                                     for p, n in ((HAND, "hand"), (OBJ, "obj")) if (sel & (lab == p)).any()}
        return terms, {}

    trainer_cls.training_losses = training_losses
    trainer_cls._pair_encode = encode


@torch.no_grad()
def held_out(trainer, a, model_raw, val_ds, ts=(0.2, 0.5, 0.8), n=64):
    """Velocity MSE per part on fixed val pairs at fixed t (seeded noise), exchange on and off."""
    from sight_of_hand.joint.dit_patch import drop as drop_cond
    model_raw.eval()
    out = {}
    g = torch.Generator().manual_seed(0)
    idx = list(range(min(n, len(val_ds))))
    amp = torch.autocast("cuda", dtype=torch.bfloat16)
    for s in range(0, len(idx), 4):
        batch = PairDataset.collate_fn([val_ds[i] for i in idx[s:s + 4]])
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        x0, cond = batch.pop("x_0"), batch.pop("cond")
        pr = {k[3:]: batch.pop(k) for k in list(batch) if k.startswith("pr_")}
        c = trainer._pair_encode(cond, batch)
        if a.estimate:
            X.set_estimate(model_raw, x0.float())
        x_e = x0.float()
        if a.ghost_sigma > 0:
            gsig, eps = ghost_eps(x0.shape[0] // 2, a, generator=g)
        if a._ss_dec is not None:  # val pairs at a fixed depth error (seeded), as training sees them
            eps = eps.cuda() if a.ghost_sigma > 0 else jitter_eps(x0.shape[0] // 2, a, generator=g).cuda()
            x0, pr = jitter_batch(a, x0, pr, eps)
        if a.ghost_sigma > 0:
            X.set_ghost(model_raw, *ghost_input(a, x_e, pr, gsig))
        for t0 in ts:
            noise = torch.randn(x0.shape, generator=g).cuda()
            t = torch.full((x0.shape[0],), t0, device="cuda")
            x_t = trainer.diffuse(x0, t, noise=noise)
            target = trainer.get_v(x0, noise, t)
            for mode in ("on", "off"):
                b = argparse.Namespace(**vars(a))
                b.no_exchange = mode == "off" or a.no_exchange
                labels, _ = set_pair_inputs(model_raw, pr, torch.zeros(x0.shape[0] // 2, dtype=torch.bool,
                                                                       device="cuda"), b, train=False)
                IX.set_imgx(model_raw, IX.patch_rays(pr["R"].float(), pr["L"].float())
                            if a.img_xattn and mode == "on" else None)
                with amp:
                    pred = model_raw(x_t, t * 1000, drop_cond(c, torch.zeros(x0.shape[0], dtype=torch.bool)))
                e = (pred.float() - target.float()).pow(2).flatten(1).mean(1)
                for p, nm in ((HAND, "hand"), (OBJ, "obj")):
                    out.setdefault(f"val/mse_{nm}_t{t0}_{mode}", []).append(e[labels == p].cpu())
    model_raw.train()
    X.set_exchange(model_raw, None, None, None, enabled=not a.no_exchange)
    X.set_estimate(model_raw, None)
    X.set_ghost(model_raw, None)
    IX.set_imgx(model_raw, None)
    return {k: float(torch.cat(v).mean()) for k, v in out.items()}


def build_ds(datasets, cfg, spec, split, TB):
    """spec: an encoding root, or 'name=root,...' (sight_of_hand.b0.mix): one Pixal3D dataset over <root>/<split>."""
    from sight_of_hand.b0 import mix
    roots = {}
    for name, d in mix.parse_sources(spec).items():
        root = Path(d) / split
        roots[name] = {"render_cond": str(root / "renders_cond"),
                       **{k: str(root / v) for k, v in TB.STAGES["ss64"]["roots"].items()}}
    return getattr(datasets, cfg["dataset"]["name"])(json.dumps(roots), **cfg["dataset"]["args"])


def boxes_table(meta_paths):
    m = pd.concat([pd.read_parquet(p) for p in meta_paths]).drop_duplicates("key")
    return {k: (list(map(float, bh)), list(map(float, bo))) for k, bh, bo in zip(m.key, m.box_hand, m.box_obj)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-data", required=True, help="hand box-crop encoding root (holds train/), or a mixture "
                    "'name=root,...' (sight_of_hand.b0.mix; the same names in --obj-data)")
    ap.add_argument("--obj-data", required=True, help="object box-crop encoding root (holds train/), or a mixture")
    ap.add_argument("--mix-weights", help="'name=w,...' per source (default: equal weight per pair)")
    ap.add_argument("--mix-seed", type=int, default=0)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine",
                    help="wsd: warmup, constant, linear decay over --decay-steps from --decay-start (resumable chunks)")
    ap.add_argument("--decay-start", type=int)
    ap.add_argument("--decay-steps", type=int, default=0)
    ap.add_argument("--hand-geo", nargs="+", required=True, help="crop record parquet(s) of the hand encoding")
    ap.add_argument("--obj-geo", nargs="+", required=True, help="crop record parquet(s) of the object encoding")
    ap.add_argument("--meta", nargs="+", required=True, help="prep meta parquet(s): key, box_hand, box_obj")
    ap.add_argument("--amodal-dir", help="per-key amodal token channels (prep_amodal.py); absent = gate off")
    ap.add_argument("--val-hand-data", help="hand encoding root holding val/ (held-out check)")
    ap.add_argument("--val-obj-data")
    ap.add_argument("--val-amodal-dir")
    ap.add_argument("--init-hand-lora", help="single-part LoRA for the hand slot (omit: scratch, zero LoRA)")
    ap.add_argument("--init-obj-lora", help="single-part LoRA for the object slot (omit: scratch, zero LoRA)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8, help="pairs per step (2x samples)")
    ap.add_argument("--batch-split", type=int)
    ap.add_argument("--lr-adapter", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--freeze-adapters", type=int, default=0, help="steps with the adapters at lr 0")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--xrank", type=int, default=128)
    ap.add_argument("--estimate", action="store_true", help="stage 1.2 (grounding): condition each part on its "
                    "first-pass latent (training: the stored latent from its own crop, flow-noised to U(0, --est-noise))")
    ap.add_argument("--est-noise", type=float, default=0.3)
    ap.add_argument("--ghost-sigma", type=float, default=0.0, help="> 0 with --estimate: the ghost input (GhostNet): "
                    "the estimate's occupancy, the object's blurred over a per-pair log-depth sd drawn log-uniform in "
                    "[--ghost-sigma-min, --ghost-sigma-max], with the object's depth error drawn from it (replaces "
                    "--rho-jitter's draw; still needs --rho-jitter > 0 for the ss decoder)")
    ap.add_argument("--ghost-sigma-min", type=float, default=0.005)
    ap.add_argument("--ghost-sigma-max", type=float, default=0.05)
    ap.add_argument("--bridge-window", type=int, default=0, help="cross-attention bridge over w^3 partner cells at "
                    "every exchange block (0: point read only)")
    ap.add_argument("--bridge-dim", type=int, default=128)
    ap.add_argument("--bridge-heads", type=int, default=4)
    ap.add_argument("--p-xoff", type=float, default=0.1)
    ap.add_argument("--box-dilate", type=float, default=1.1)
    ap.add_argument("--no-box-gate", action="store_true")
    ap.add_argument("--no-exchange", action="store_true", help="adapters only (control)")
    ap.add_argument("--img-xattn", action="store_true", help="depth-free cross-attention to the partner crop's DINO "
                    "tokens (sight_of_hand.pair.img_xattn), zero-init, after blocks imgx_every-1, 2 imgx_every-1, ...")
    ap.add_argument("--imgx-every", type=int, default=4)
    ap.add_argument("--imgx-dim", type=int, default=256)
    ap.add_argument("--imgx-heads", type=int, default=8)
    ap.add_argument("--imgx-ctx", type=int, default=0, help="width of cond['proj'] (0: model.proj_in_channels)")
    ap.add_argument("--init-pair", help="train_pair.py checkpoint to start from (trainable tensors), e.g. pair_s0")
    ap.add_argument("--rho-jitter", type=float, default=0.0, help="sd of the object's log-depth error (0: exact depth)")
    ap.add_argument("--rho-jitter-tail-p", type=float, default=0.05)
    ap.add_argument("--rho-jitter-tail-sd", type=float, default=0.08)
    ap.add_argument("--rho-jitter-p0", type=float, default=0.2, help="share of pairs kept at the exact depth")
    ap.add_argument("--rho-jitter-pool", help="parquet of log rho residuals (column dlog) to draw from instead")
    ap.add_argument("--rho-jitter-scale", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="sight-of-hand-b0")
    ap.add_argument("--run-name", default="pair_v1")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    a.amodal_gate = bool(a.amodal_dir)
    a._checked, a._unused = False, []
    import train_b0 as TB
    from sight_of_hand.b0 import mix
    px = os.environ.get("PX", ".")
    sys.path.insert(0, px)
    from pixal3d import datasets, models, trainers
    targs = argparse.Namespace(stage="ss64", lr=a.lr_new, ema=a.ema, steps=a.steps, batch=a.batch,
                               batch_split=a.batch_split, save_every=a.save_every, log_every=a.log_every,
                               workers=a.workers, image_size=None, dino_size=None, grad_ckpt=False, rank=a.rank,
                               alpha=a.alpha, data=a.obj_data)
    if a.batch_split and a.batch % a.batch_split:
        raise SystemExit("--batch (pairs) must be divisible by --batch-split so micro-batches hold whole pairs")
    cfg = TB.build_cfg(targs, px)
    cfg["pair"] = {k: v for k, v in vars(a).items() if not k.startswith("_")}
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(Path(a.out) / "config.json", "w"), indent=1, default=str)

    jitter_on = a.rho_jitter > 0 or bool(a.rho_jitter_pool)
    a._pool = None
    if a.rho_jitter_pool:
        a._pool = torch.tensor(pd.read_parquet(a.rho_jitter_pool)["dlog"].to_numpy(), dtype=torch.float32)
        print(f"rho jitter pool: {len(a._pool)} residuals, |dlog| median {float(a._pool.abs().median()):.4f}", flush=True)
    boxes = boxes_table(a.meta)
    geo_h, geo_o = geo_table(a.hand_geo), geo_table(a.obj_geo)
    ds = PairDataset(build_ds(datasets, cfg, a.hand_data, "train", TB),
                     build_ds(datasets, cfg, a.obj_data, "train", TB), geo_h, geo_o, boxes, a.amodal_dir,
                     with_occ=False)
    print(f"dataset: {ds.stats}", flush=True)
    if jitter_on:
        k0 = ds.keys[0]
        root0, name0, _ = ds.inst[OBJ][k0]
        a._occ_check = (root0, name0)
    srcs = list(mix.parse_sources(a.hand_data))
    if len(srcs) > 1 or a.mix_weights:
        st = ds.reweight(mix.parse_weights(a.mix_weights, srcs), seed=a.mix_seed)
        print(f"mixture: {json.dumps(st)}", flush=True)
        json.dump(st, open(Path(a.out) / "mixture.json", "w"), indent=1)
    val_ds = None
    if a.val_hand_data and a.val_obj_data:
        val_ds = PairDataset(build_ds(datasets, cfg, a.val_hand_data, "val", TB),
                             build_ds(datasets, cfg, a.val_obj_data, "val", TB), geo_h, geo_o, boxes,
                             a.val_amodal_dir)
        print(f"held-out: {val_ds.stats}", flush=True)

    wandb_run = None
    if a.wandb:
        import wandb
        wandb_run = wandb.init(project=a.wandb_project, name=a.run_name, config=cfg, dir=a.out, resume="allow",
                               id=a.run_name)
    mcfg = cfg["models"]["denoiser"]
    model = getattr(models, mcfg["name"])(**mcfg["args"]).cuda()
    TB.load_released(model, TB.STAGES["ss64"]["weights"])
    GL.inject(model, a.rank, a.alpha)
    # no init LoRA = the slot starts at base Pixal3D (lora_B zero, lora_A Kaiming): training the pair from scratch
    nh = GL.load_slot(model, torch.load(a.init_hand_lora, map_location="cuda"), "hand") if a.init_hand_lora else 0
    no = GL.load_slot(model, torch.load(a.init_obj_lora, map_location="cuda"), "obj") if a.init_obj_lora else 0
    GL.add_part_embedding(model)
    xb = X.install(model, every=a.every, rank=a.xrank, window=a.bridge_window, attn_dim=a.bridge_dim,
                   attn_heads=a.bridge_heads)
    if a.estimate:
        X.install_estimate(model, ghost=a.ghost_sigma > 0)
    if a.img_xattn:
        ib = IX.install(model, every=a.imgx_every, d=a.imgx_dim, heads=a.imgx_heads, ctx=a.imgx_ctx or None)
        print(f"image cross-attention blocks {ib}", flush=True)
    print(f"slots: hand {nh} tensors from {a.init_hand_lora or 'scratch'}, obj {no} from {a.init_obj_lora or 'scratch'}; "
          f"exchange blocks {xb}",
          flush=True)
    if a.init_pair:
        sd = torch.load(a.init_pair, map_location="cuda")
        own = {k for k, p in model.named_parameters() if trainable(k)}
        miss = own - set(sd)
        new_bridge = {k for k in miss if ".attn." in k or "pair_estimate" in k or "pair_ghost" in k
                     or "pair_imgx" in k}  # new zero-init modules (bridge, estimate)
        if miss - new_bridge:
            raise KeyError(f"--init-pair lacks {len(miss - new_bridge)} trainable tensors, e.g. "
                           f"{sorted(miss - new_bridge)[:5]}")
        model.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=False)
        print(f"init pair: {len(own) - len(new_bridge)} tensors from {a.init_pair}, {len(new_bridge)} new (bridge)",
              flush=True)
    a._ss_enc = a._ss_dec = None
    if jitter_on:
        # The train shards keep only the 512 shape latents, so the object's 64^3 occupancy is decoded from its stored
        # stage 1 latent (ss VAE decoder) and re-encoded after the depth rescale. Check: decode -> encode returns the
        # stored latent, and (where the 1024 latent exists) the decoded occupancy matches the encoded cells.
        a._ss_enc, a._ss_dec = TB.load_frozen(SS_ENC), TB.load_frozen(SS_DEC)
        root0, name0 = a._occ_check
        ss = root0["ss_latent"] if isinstance(root0, dict) else json.loads(root0)["ss_latent"] if isinstance(root0, str) and root0.startswith("{") else str(root0)
        z_st = torch.from_numpy(np.load(Path(ss) / name0 / "view00.npz")["z"].astype(np.float32)).cuda()
        with torch.no_grad():
            o0 = (a._ss_dec(z_st[None]) > 0)[0, 0].to(torch.uint8)
        print(f"occupancy check {name0}: decoded {int(o0.sum())} cells of 64^3", flush=True)
        assert o0.sum() > 0, "empty decoded object occupancy"
        try:
            og = occ64(root0, name0).cuda()
            print(f"decoded vs encoded cells IoU {float((og & o0).sum() / (og | o0).sum()):.4f}", flush=True)
        except FileNotFoundError:
            pass
        with torch.no_grad():
            z_re = a._ss_enc(o0[None, None].float().cuda(), sample_posterior=False)[0].float()
            z_id = a._ss_enc(rescale_occ(o0[None].cuda(), torch.ones(1, device="cuda"),
                                         torch.full((1,), 0.3, device="cuda"))[:, None], sample_posterior=False)[0].float()
        rel = float((z_re - z_st).norm() / z_st.norm())
        rel_id = float((z_id - z_st).norm() / z_st.norm())
        print(f"re-encode check: |z - z_stored| / |z_stored| = {rel:.4f} (identity rescale {rel_id:.4f})", flush=True)
        assert rel < 0.05 and rel_id < 0.05, "re-encoded occupancy does not match the stored stage 1 target"
        print(f"rho jitter: sd {a.rho_jitter} tail {a.rho_jitter_tail_p}@{a.rho_jitter_tail_sd} p0 {a.rho_jitter_p0}"
              f"{' pool ' + a.rho_jitter_pool if a.rho_jitter_pool else ''} x{a.rho_jitter_scale}", flush=True)
    for n_, p in model.named_parameters():
        p.requires_grad = trainable(n_)
    tot = sum(p.numel() for p in model.parameters())
    groups = {"adapter": [p for n_, p in model.named_parameters() if p.requires_grad and not is_new(n_)],
              "new": [p for n_, p in model.named_parameters() if p.requires_grad and is_new(n_)]}
    print(f"trainable: adapters {sum(p.numel() for p in groups['adapter']):,}, new "
          f"{sum(p.numel() for p in groups['new']):,} of {tot:,}", flush=True)
    tcls = getattr(trainers, cfg["trainer"]["name"])
    patch_checkpoints(tcls, model)
    install_losses(tcls, a, model)
    step = None
    if a.resume:
        fs = glob.glob(os.path.join(a.out, "ckpts", "misc_step*.pt"))
        step = max(int(Path(x).stem.split("step")[-1]) for x in fs) if fs else None
    tr_args = copy.deepcopy(cfg["trainer"]["args"])
    orig_init = tcls.init_models_and_more

    def init_models_and_more(self, **kw):  # two-group optimizer in place before any checkpoint load (resume)
        orig_init(self, **kw)
        ids = {id(p) for p in self.master_params}
        assert all(id(p) in ids for g in groups.values() for p in g), "amp mode expected: master = model params"
        self.optimizer = torch.optim.AdamW([{"params": groups["adapter"], "lr": a.lr_adapter, "weight_decay": 0.0},
                                            {"params": groups["new"], "lr": a.lr_new, "weight_decay": 0.0}],
                                           betas=(0.9, 0.99))
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, [mix.lr_multiplier(a.schedule, a.warmup, a.steps, a.decay_start, a.decay_steps,
                                               hold=a.freeze_adapters),
                             mix.lr_multiplier(a.schedule, a.warmup, a.steps, a.decay_start, a.decay_steps)])
        self.lr_scheduler_config = {"name": "LambdaLR"}
        self.grad_clip = GroupClip(groups, 1.0)

    tcls.init_models_and_more = init_models_and_more
    trainer = tcls({"denoiser": model}, ds, **tr_args, output_dir=a.out, load_dir=a.out, step=step,
                   wandb_run=wandb_run)
    if trainer.is_master and trainer.writer is None:
        class _W:
            def close(self):
                pass

            def add_scalar(self, *a_, **k_):
                pass
        trainer.writer = _W()
    if val_ds is not None and a.val_every:
        orig_step = trainer.run_step

        def run_step(data_list):
            log = orig_step(data_list)
            s = trainer.step + 1
            if s == 1 or s % a.val_every == 0:
                v = held_out(trainer, a, model, val_ds)
                print(f"[val step {s}] " + " ".join(f"{k}={x:.4f}" for k, x in sorted(v.items())), flush=True)
                if wandb_run is not None:
                    wandb_run.log(v, step=s)
                with open(Path(a.out) / "val.jsonl", "a") as f:
                    f.write(json.dumps({"step": s, **v}) + "\n")
            return log
        trainer.run_step = run_step
    trainer.run()
    trainer.save(non_blocking=False)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if trainable(k)}
    torch.save(sd, Path(a.out) / "pair_final_raw.pt")
    if trainer.is_master:
        ema = trainer._master_params_to_state_dicts(trainer.ema_params[0])["denoiser"]
        ema = {k: v.detach().cpu() for k, v in ema.items()}
        torch.save(ema, Path(a.out) / f"pair_final_ema{a.ema}.pt")
        model.load_state_dict(ema, strict=False)
        for p in ("hand", "obj"):
            torch.save(GL.export_slot(model, p), Path(a.out) / f"lora_{p}_ema{a.ema}.pt")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
