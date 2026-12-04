"""Paired Pixal3D stage 1 training (spec "Paired Pixal3D hand-object flow (stage 1)", section Training). GPU; run from a
Pixal3D checkout (PX).

Model   Pixal3D ss64 DiT, released weights frozen; gated LoRA (sight_of_hand.pair.gated_lora) with a hand slot
        (--init-hand-lora: C1 hand or its box-crop retrain) and an object slot (--init-obj-lora: C1-box); a zero-init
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
Deep    --sdf-weight > 0 (deep supervision): a head (LayerNorm + Linear per part, model.pair_sdf_head) reads the
        residual stream after block --sdf-block and predicts each token's signed distance to the partner's GT surface
        (--sdf-dir: <key>.npz from prep_sdf.py, mm / 30); loss += w * smooth-L1 weighted by (1 - t) and by
        1 + --sdf-near-weight on tokens within 20 mm of the partner (not on CFG-dropped pairs). Held-out: val/sdf_mae_*.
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

PR = ("label", "R", "r", "L", "box", "amodal", "has_amodal", "sdf", "has_sdf")
SDF_SCALE = 30.0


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

    def __init__(self, ds_h, ds_o, geo_h, geo_o, boxes, amodal_dir=None, sdf_dir=None):
        ih = {x[1]: x for x in ds_h.instances}
        io_ = {x[1]: x for x in ds_o.instances}
        self.keys = sorted(k for k in ih if k in io_ and k in geo_h and k in geo_o and k in boxes)
        self.ds, self.inst = (ds_h, ds_o), (ih, io_)
        self.geo, self.boxes = (geo_h, geo_o), boxes
        self.amodal_dir = Path(amodal_dir) if amodal_dir else None
        self.sdf_dir = Path(sdf_dir) if sdf_dir else None
        self.stats = {"hand_instances": len(ih), "obj_instances": len(io_), "pairs": len(self.keys)}

    def __len__(self):
        return len(self.keys)

    def _amodal(self, key):
        if self.amodal_dir is not None:
            p = self.amodal_dir / f"{key}.npz"
            if p.exists():
                z = np.load(p)
                return [torch.from_numpy(z[n].astype(np.float32) / 255.0) for n in ("hand", "obj")], 1.0
        return [torch.zeros(16 ** 3, 3)] * 2, 0.0

    def _sdf(self, key):
        if self.sdf_dir is not None:
            p = self.sdf_dir / f"{key}.npz"
            if p.exists():
                z = np.load(p)
                return [torch.from_numpy(z[n].astype(np.float32) / SDF_SCALE) for n in ("hand", "obj")], 1.0
        return [torch.zeros(16 ** 3)] * 2, 0.0

    def __getitem__(self, i):
        for _ in range(10):
            key = self.keys[i]
            try:
                packs = []
                am, has = self._amodal(key)
                sdf, has_sdf = self._sdf(key)
                for part, (ds, inst, geo) in enumerate(zip(self.ds, self.inst, self.geo)):
                    root, name, _ = inst[key]
                    p = ds.get_instance(root, name)
                    R, r, L = geo[key]
                    p.update(pr_label=torch.tensor(part), pr_R=torch.from_numpy(R), pr_r=torch.tensor(r),
                             pr_L=torch.tensor(L), pr_box=torch.tensor(self.boxes[key][part], dtype=torch.float32),
                             pr_amodal=am[part], pr_has_amodal=torch.tensor(has),
                             pr_sdf=sdf[part], pr_has_sdf=torch.tensor(has_sdf))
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


class SDFHead(torch.nn.Module):
    """Deep supervision readout: per direction (index HAND = hand tokens -> distance to the object), LN + Linear."""

    def __init__(self, ch):
        super().__init__()
        self.heads = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.LayerNorm(ch), torch.nn.Linear(ch, 1))
                                          for _ in range(2)])


def install_sdf_head(model, block):
    model.pair_sdf_head = SDFHead(model.model_channels).to(next(model.parameters()).device)
    model._sdf_feat = None

    def hook(module, args, out):  # registered after the exchange hooks: sees the block's output with its exchange
        model._sdf_feat = out
    model.blocks[block].register_forward_hook(hook)


def sdf_predict(model, labels):
    f = model._sdf_feat
    out = torch.zeros(f.shape[:2], device=f.device, dtype=torch.float32)
    for d, h in enumerate(model.pair_sdf_head.heads):
        m = labels == d
        if bool(m.any()):
            x = f[m]
            if not torch.is_autocast_enabled():  # held-out runs without autocast: bf16 features, fp32 head
                x = x.to(h[1].weight.dtype)
            out[m] = h(x).squeeze(-1).float()
    return out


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
        t = self.sample_t(P).to(dev).float().repeat_interleave(2)
        noise = torch.randn_like(x_0)
        x_t = self.diffuse(x_0, t, noise=noise)
        target = self.get_v(x_0, noise, t)
        drop_pair = torch.rand(P, device=dev) < self.p_uncond
        c = drop_cond(c, drop_pair.repeat_interleave(2))
        labels, gate = set_pair_inputs(model_raw, pr, drop_pair, a, train=True)
        pred = self.training_models["denoiser"](x_t, t * 1000, c)
        err = (pred.float() - target.float()).pow(2).flatten(1).mean(1)
        terms = edict()
        terms["mse_hand"] = err[labels == HAND].mean()
        terms["mse_obj"] = err[labels == OBJ].mean()
        terms["loss"] = terms["mse_hand"] + terms["mse_obj"]
        if a.sdf_weight > 0:
            y = pr["sdf"].float()
            yh = sdf_predict(model_raw, labels)
            keep = ((pr["has_sdf"] > 0) & ~drop_pair.repeat_interleave(2)).float()
            near = (y.abs() < 20 / SDF_SCALE).float()
            w = (1 + a.sdf_near_weight * near) * ((1 - t) * keep)[:, None]
            ls = F.smooth_l1_loss(yh, y, beta=0.1, reduction="none")
            terms["sdf"] = (ls * w).sum() / w.sum().clamp_min(1e-6)
            terms["loss"] = terms["loss"] + a.sdf_weight * terms["sdf"]
            e_mm = ((yh - y).abs() * SDF_SCALE).detach()
            terms["sdf_mae_mm"] = (e_mm * keep[:, None]).sum() / (keep.sum() * y.shape[1]).clamp_min(1)
            nk = near * keep[:, None]
            terms["sdf_near_mae_mm"] = (e_mm * nk).sum() / nk.sum().clamp_min(1)
        terms["exchange_on"] = (gate.amax(1) > 0).float().mean().detach()
        terms["inside_frac"] = gate.mean().detach()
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
                with amp:
                    pred = model_raw(x_t, t * 1000, drop_cond(c, torch.zeros(x0.shape[0], dtype=torch.bool)))
                e = (pred.float() - target.float()).pow(2).flatten(1).mean(1)
                for p, nm in ((HAND, "hand"), (OBJ, "obj")):
                    out.setdefault(f"val/mse_{nm}_t{t0}_{mode}", []).append(e[labels == p].cpu())
                if a.sdf_weight > 0 and bool((pr["has_sdf"] > 0).any()):
                    y = pr["sdf"].float()
                    err = (sdf_predict(model_raw, labels) - y).abs() * SDF_SCALE
                    ok = pr["has_sdf"] > 0
                    for p, nm in ((HAND, "hand"), (OBJ, "obj")):
                        m = ok & (labels == p)
                        out.setdefault(f"val/sdf_mae_{nm}_t{t0}_{mode}", []).append(err[m].flatten().cpu())
                        nr = (y[m].abs() < 10 / SDF_SCALE)
                        out.setdefault(f"val/sdf_near_mae_{nm}_t{t0}_{mode}", []).append(err[m][nr].cpu())
    model_raw.train()
    X.set_exchange(model_raw, None, None, None, enabled=not a.no_exchange)
    return {k: float(torch.cat(v).mean()) for k, v in out.items()}


def build_ds(datasets, cfg, root, TB):
    roots = {"dexycb": {"render_cond": str(Path(root) / "renders_cond"),
                        **{k: str(Path(root) / v) for k, v in TB.STAGES["ss64"]["roots"].items()}}}
    return getattr(datasets, cfg["dataset"]["name"])(json.dumps(roots), **cfg["dataset"]["args"])


def boxes_table(meta_paths):
    m = pd.concat([pd.read_parquet(p) for p in meta_paths]).drop_duplicates("key")
    return {k: (list(map(float, bh)), list(map(float, bo))) for k, bh, bo in zip(m.key, m.box_hand, m.box_obj)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-data", required=True, help="hand box-crop encoding root (holds train/)")
    ap.add_argument("--obj-data", required=True, help="object box-crop encoding root (holds train/)")
    ap.add_argument("--hand-geo", nargs="+", required=True, help="crop record parquet(s) of the hand encoding")
    ap.add_argument("--obj-geo", nargs="+", required=True, help="crop record parquet(s) of the object encoding")
    ap.add_argument("--meta", nargs="+", required=True, help="prep meta parquet(s): key, box_hand, box_obj")
    ap.add_argument("--amodal-dir", help="per-key amodal token channels (prep_amodal.py); absent = gate off")
    ap.add_argument("--val-hand-data", help="hand encoding root holding val/ (held-out check)")
    ap.add_argument("--val-obj-data")
    ap.add_argument("--val-amodal-dir")
    ap.add_argument("--sdf-dir", help="per-key partner signed distances (prep_sdf.py), deep supervision targets")
    ap.add_argument("--val-sdf-dir")
    ap.add_argument("--sdf-weight", type=float, default=0.0, help="deep supervision weight (0 = off)")
    ap.add_argument("--sdf-block", type=int, default=15)
    ap.add_argument("--sdf-near-weight", type=float, default=4.0)
    ap.add_argument("--init-hand-lora", required=True)
    ap.add_argument("--init-obj-lora", required=True)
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
    ap.add_argument("--p-xoff", type=float, default=0.1)
    ap.add_argument("--box-dilate", type=float, default=1.1)
    ap.add_argument("--no-box-gate", action="store_true")
    ap.add_argument("--no-exchange", action="store_true", help="adapters only (control)")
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

    boxes = boxes_table(a.meta)
    geo_h, geo_o = geo_table(a.hand_geo), geo_table(a.obj_geo)
    ds = PairDataset(build_ds(datasets, cfg, Path(a.hand_data) / "train", TB),
                     build_ds(datasets, cfg, Path(a.obj_data) / "train", TB), geo_h, geo_o, boxes, a.amodal_dir,
                     a.sdf_dir)
    print(f"dataset: {ds.stats}", flush=True)
    val_ds = None
    if a.val_hand_data and a.val_obj_data:
        val_ds = PairDataset(build_ds(datasets, cfg, Path(a.val_hand_data) / "val", TB),
                             build_ds(datasets, cfg, Path(a.val_obj_data) / "val", TB), geo_h, geo_o, boxes,
                             a.val_amodal_dir, a.val_sdf_dir)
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
    nh = GL.load_slot(model, torch.load(a.init_hand_lora, map_location="cuda"), "hand")
    no = GL.load_slot(model, torch.load(a.init_obj_lora, map_location="cuda"), "obj")
    GL.add_part_embedding(model)
    xb = X.install(model, every=a.every, rank=a.xrank)
    if a.sdf_weight > 0:
        if not a.sdf_dir:
            raise SystemExit("--sdf-weight needs --sdf-dir")
        install_sdf_head(model, a.sdf_block)
        print(f"deep supervision: head after block {a.sdf_block}, weight {a.sdf_weight}", flush=True)
    print(f"slots: hand {nh} tensors from {a.init_hand_lora}, obj {no} from {a.init_obj_lora}; exchange blocks {xb}",
          flush=True)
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
            self.optimizer, [lr_lambda(a.warmup, a.steps, a.freeze_adapters), lr_lambda(a.warmup, a.steps)])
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
