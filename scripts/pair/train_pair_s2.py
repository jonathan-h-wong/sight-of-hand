"""Paired Pixal3D stage 2 (shape 512) training: the hand and object of a frame are generated together, with gated
hand/object LoRA slots and a geometric exchange between them (sight_of_hand.pair.sparse). GPU; run from a Pixal3D
checkout (PX). The stage 2 counterpart of train_pair.py; stage 1 is untouched (any stage 1 pair checkpoint feeds it).

Model   Pixal3D shape512 sparse DiT, released weights frozen; slots from scratch (zero LoRA) or from single-part
        shape512 LoRAs (--init-hand-lora / --init-obj-lora); zero-init part embedding; exchange every --every-th block.
Data    one pair per frame: the hand and object box-crop encodings (shape latents at 512 on GT 32^3 cells, as the
        single-part stage 2 trains), joined by key; crop records per part; boxes for the overlap gate. Mixtures as
        train_pair.py ('name=root,...', --mix-weights). Batch rows are pairs [hand, obj, ...]; --batch counts pairs.
Step    one t per pair (stage 2's schedule), independent noise per part; CFG drop per pair (image features and
        exchange together); exchange gate = (not dropped) * (random keep, 1 - --p-xoff) * (boxes overlap, unless
        --no-box-gate); loss = hand velocity MSE + object velocity MSE (token mean per sample, then mean per part).
Optim   AdamW: adapters (--lr-adapter) and new parts (--lr-new: exchange, part embedding); --schedule as train_pair.py.
Watch   every --val-every steps a held-out velocity MSE per part at t 0.2 / 0.5 / 0.8, exchange on and off.
Saves   trainable tensors only; pair512_final_{raw,ema<r>}.pt, and the slots as single-part LoRAs
        (lora512_{hand,obj}_ema<r>.pt: the exchange-off model for the stock per-part cascade).
"""
import argparse
import copy
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
sys.path.insert(0, str(ROOT / "scripts" / "pair"))
from sight_of_hand.pair import HAND, OBJ  # noqa: E402
from sight_of_hand.pair import exchange as X  # noqa: E402
from sight_of_hand.pair import gated_lora as GL  # noqa: E402
from sight_of_hand.pair import sparse as PS  # noqa: E402
import train_pair as TP  # noqa: E402

STAGE = "shape512"


class PairDatasetS2(TP.PairDataset):
    """Pairs of sparse shape-latent samples. loads (per pair: hand + object tokens) for Pixal3D's balanced sampler;
    collate keeps pairs whole when the trainer splits a batch (split_size)."""

    def __init__(self, ds_h, ds_o, *args, **kw):
        super().__init__(ds_h, ds_o, *args, **kw)
        self._load = [{x[1]: ld for x, ld in zip(d.instances, d.loads)} for d in (ds_h, ds_o)]
        self._refresh_loads()

    def _refresh_loads(self):
        self.loads = [int(self._load[0][k]) + int(self._load[1][k]) for k in self.keys]

    def reweight(self, weights, seed=0):
        st = super().reweight(weights, seed)
        self._refresh_loads()
        return st

    def __getitem__(self, i):
        packs = super().__getitem__(i)
        for p in packs:  # stage 1 extras the sparse collate would try to stack
            p.pop("pr_amodal", None)
            p.pop("pr_has_amodal", None)
        return packs

    def collate_fn(self, batch, split_size=None):
        n = len(batch)
        k = split_size or 1
        if n % k:
            raise ValueError(f"{n} pairs do not split into {k} whole-pair groups")
        groups = [batch[i * n // k:(i + 1) * n // k] for i in range(k)]
        packs = [self.ds[0].collate_fn([p for pair in g for p in pair]) for g in groups]
        return packs[0] if split_size is None else packs


def build_ds(datasets, cfg, spec, split, TB):
    from sight_of_hand.b0 import mix
    roots = {}
    for name, d in mix.parse_sources(spec).items():
        root = Path(d) / split
        roots[name] = {"render_cond": str(root / "renders_cond"),
                       **{k: str(root / v) for k, v in TB.STAGES[STAGE]["roots"].items()}}
    return getattr(datasets, cfg["dataset"]["name"])(json.dumps(roots), **cfg["dataset"]["args"])


def encode(self, cond, kw, coords):
    """Image features at the tokens (cond) and the unconditioned features (neg), as the stock get_cond."""
    kw = dict(kw)
    kw["coords"] = coords
    cam = self._extract_camera_info(kw)
    return self.encode_image_proj(cond, camera_angle_x=cam["camera_angle_x"], distance=cam["distance"],
                                  mesh_scale=cam["mesh_scale"], transform_matrix=cam.get("transform_matrix"),
                                  coords=coords)


def drop_cond(c, neg, drop_s, coords):
    """Per-sample CFG drop: drop_s (B,) bool -> global rows and the dropped samples' token rows from neg."""
    out = dict(c)
    g = c["global"]
    out["global"] = torch.where(drop_s.view(-1, *[1] * (g.ndim - 1)), neg["global"], g)
    tok = drop_s[coords[:, 0].long()]
    out["proj"] = torch.where(tok.view(-1, 1), neg["proj"], c["proj"])
    return out


def set_pair_inputs(model, pr, coords, drop_pair, a, train=True):
    labels = pr["label"].long()
    assert bool((labels[0::2] == HAND).all() and (labels[1::2] == OBJ).all()), "batch rows must be [hand, obj] pairs"
    P = labels.shape[0] // 2
    on = ~drop_pair
    if train and a.p_xoff > 0:
        on = on & (torch.rand(P, device=labels.device) >= a.p_xoff)
    if not a.no_box_gate:
        on = on & X.boxes_overlap(pr["box"][0::2].float(), pr["box"][1::2].float(), a.box_dilate)
    gate = on.float().repeat_interleave(2)
    PS.set_pair(model, labels, coords, pr["R"].float(), pr["r"].float(), pr["L"].float(), gate,
                enabled=not a.no_exchange)
    return labels, gate


def per_sample(se, layout):
    return torch.stack([se[l].mean() for l in layout])


def install_losses(trainer_cls, a, model_raw):
    from easydict import EasyDict as edict

    def training_losses(self, x_0, cond=None, **kw):
        pr = {k[3:]: kw.pop(k) for k in list(kw) if k.startswith("pr_")}
        B, dev = x_0.shape[0], x_0.device
        P = B // 2
        t = self.sample_t(P).to(dev).float().repeat_interleave(2)
        noise = x_0.replace(torch.randn_like(x_0.feats))
        x_t = self.diffuse(x_0, t, noise=noise)
        target = self.get_v(x_0, noise, t)
        c, neg = encode(self, cond, kw, x_0.coords)
        drop_pair = torch.rand(P, device=dev) < self.p_uncond
        c = drop_cond(c, neg, drop_pair.repeat_interleave(2), x_0.coords)
        labels, gate = set_pair_inputs(model_raw, pr, x_0.coords, drop_pair, a, train=True)
        pred = self.training_models["denoiser"](x_t, t * 1000, c)
        se = ((pred.feats.float() - target.feats.float()) ** 2).mean(1)
        err = per_sample(se, x_0.layout)
        terms = edict()
        terms["mse_hand"] = err[labels == HAND].mean()
        terms["mse_obj"] = err[labels == OBJ].mean()
        terms["loss"] = terms["mse_hand"] + terms["mse_obj"]
        terms["exchange_on"] = gate[0::2].mean().detach()
        if not a._checked:
            a._checked = True
            named = [(n_, p_) for n_, p_ in model_raw.named_parameters() if p_.requires_grad]
            gr = torch.autograd.grad(terms["loss"], [p_ for _, p_ in named], retain_graph=True, allow_unused=True)
            miss = [n_ for (n_, _), g_ in zip(named, gr) if g_ is None]
            print(f"[grad check] {len(miss)} of {len(named)} trainable tensors outside the loss graph: {miss[:8]}",
                  flush=True)
            a._unused = [p_ for (n_, p_), g_ in zip(named, gr) if g_ is None]
        if a._unused:  # an all-gated-off micro-batch leaves the exchange out of the graph; keep every grad defined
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


@torch.no_grad()
def held_out(trainer, a, model_raw, val_ds, ts=(0.2, 0.5, 0.8), n=32):
    model_raw.eval()
    out = {}
    g = torch.Generator().manual_seed(0)
    amp = torch.autocast("cuda", dtype=torch.bfloat16)
    for s in range(0, min(n, len(val_ds)), 2):
        batch = val_ds.collate_fn([val_ds[i] for i in range(s, min(s + 2, len(val_ds)))])
        batch = {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in batch.items()}
        x0, cond = batch.pop("x_0"), batch.pop("cond")
        pr = {k[3:]: batch.pop(k) for k in list(batch) if k.startswith("pr_")}
        c, _ = encode(trainer, cond, batch, x0.coords)
        P = x0.shape[0] // 2
        for t0 in ts:
            noise = x0.replace(torch.randn(x0.feats.shape, generator=g).cuda())
            t = torch.full((x0.shape[0],), t0, device="cuda")
            x_t = trainer.diffuse(x0, t, noise=noise)
            target = trainer.get_v(x0, noise, t)
            for mode in ("on", "off"):
                b = argparse.Namespace(**vars(a))
                b.no_exchange = mode == "off" or a.no_exchange
                labels, _ = set_pair_inputs(model_raw, pr, x0.coords, torch.zeros(P, dtype=torch.bool, device="cuda"),
                                            b, train=False)
                with amp:
                    pred = model_raw(x_t, t * 1000, c)
                e = per_sample(((pred.feats.float() - target.feats.float()) ** 2).mean(1), x0.layout)
                for p, nm in ((HAND, "hand"), (OBJ, "obj")):
                    out.setdefault(f"val/mse_{nm}_t{t0}_{mode}", []).append(e[labels == p].cpu())
    model_raw.train()
    PS.clear(model_raw)
    return {k: float(torch.cat(v).mean()) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-data", required=True)
    ap.add_argument("--obj-data", required=True)
    ap.add_argument("--mix-weights")
    ap.add_argument("--mix-seed", type=int, default=0)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="wsd")
    ap.add_argument("--decay-start", type=int)
    ap.add_argument("--decay-steps", type=int, default=0)
    ap.add_argument("--hand-geo", nargs="+", required=True)
    ap.add_argument("--obj-geo", nargs="+", required=True)
    ap.add_argument("--meta", nargs="+", required=True)
    ap.add_argument("--val-hand-data")
    ap.add_argument("--val-obj-data")
    ap.add_argument("--init-hand-lora", help="single-part shape512 LoRA for the hand slot (omit: scratch)")
    ap.add_argument("--init-obj-lora")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8, help="pairs per step (2x samples)")
    ap.add_argument("--batch-split", type=int)
    ap.add_argument("--lr-adapter", type=float, default=2e-4)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--xrank", type=int, default=128)
    ap.add_argument("--scales", default="1,3,5")
    ap.add_argument("--p-xoff", type=float, default=0.1)
    ap.add_argument("--box-dilate", type=float, default=1.1)
    ap.add_argument("--no-box-gate", action="store_true")
    ap.add_argument("--no-exchange", action="store_true", help="slots only (control)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="sight-of-hand-b0")
    ap.add_argument("--run-name", default="pair512_v1")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    a._checked, a._unused = False, []
    import train_b0 as TB
    from sight_of_hand.b0 import mix
    px = os.environ.get("PX", ".")
    sys.path.insert(0, px)
    from pixal3d import datasets, models, trainers
    targs = argparse.Namespace(stage=STAGE, lr=a.lr_adapter, ema=a.ema, steps=a.steps, batch=a.batch,
                               batch_split=a.batch_split, save_every=a.save_every, log_every=a.log_every,
                               workers=a.workers, image_size=None, dino_size=None, grad_ckpt=False, rank=a.rank,
                               alpha=a.alpha, data=a.obj_data)
    if a.batch_split and a.batch % a.batch_split:
        raise SystemExit("--batch (pairs) must be divisible by --batch-split so micro-batches hold whole pairs")
    cfg = TB.build_cfg(targs, px)
    cfg["pair512"] = {k: v for k, v in vars(a).items() if not k.startswith("_")}
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(Path(a.out) / "config.json", "w"), indent=1, default=str)

    boxes = TP.boxes_table(a.meta)
    geo_h, geo_o = TP.geo_table(a.hand_geo), TP.geo_table(a.obj_geo)
    ds = PairDatasetS2(build_ds(datasets, cfg, a.hand_data, "train", TB),
                       build_ds(datasets, cfg, a.obj_data, "train", TB), geo_h, geo_o, boxes)
    print(f"dataset: {ds.stats}", flush=True)
    srcs = list(mix.parse_sources(a.hand_data))
    if len(srcs) > 1 or a.mix_weights:
        st = ds.reweight(mix.parse_weights(a.mix_weights, srcs), seed=a.mix_seed)
        print(f"mixture: {json.dumps(st)}", flush=True)
        json.dump(st, open(Path(a.out) / "mixture.json", "w"), indent=1)
    val_ds = None
    if a.val_hand_data and a.val_obj_data:
        val_ds = PairDatasetS2(build_ds(datasets, cfg, a.val_hand_data, "val", TB),
                               build_ds(datasets, cfg, a.val_obj_data, "val", TB), geo_h, geo_o, boxes)
        print(f"held-out: {val_ds.stats}", flush=True)

    wandb_run = None
    if a.wandb:
        import wandb
        wandb_run = wandb.init(project=a.wandb_project, name=a.run_name, config=cfg, dir=a.out, resume="allow",
                               id=a.run_name)
    mcfg = cfg["models"]["denoiser"]
    model = getattr(models, mcfg["name"])(**mcfg["args"]).cuda()
    TB.load_released(model, TB.STAGES[STAGE]["weights"])
    PS.inject(model, a.rank, a.alpha)
    nh = GL.load_slot(model, torch.load(a.init_hand_lora, map_location="cuda"), "hand") if a.init_hand_lora else 0
    no = GL.load_slot(model, torch.load(a.init_obj_lora, map_location="cuda"), "obj") if a.init_obj_lora else 0
    if (a.init_hand_lora and not nh) or (a.init_obj_lora and not no):
        raise SystemExit(f"init LoRA loaded no tensors (hand {nh}, obj {no})")
    GL.add_part_embedding(model)
    xb = PS.install(model, every=a.every, rank=a.xrank, scales=tuple(int(s) for s in a.scales.split(",")))
    print(f"slots: hand {nh} tensors from {a.init_hand_lora or 'scratch'}, obj {no} from {a.init_obj_lora or 'scratch'}; "
          f"exchange blocks {xb}", flush=True)
    for n_, p in model.named_parameters():
        p.requires_grad = TP.trainable(n_)
    tot = sum(p.numel() for p in model.parameters())
    groups = {"adapter": [p for n_, p in model.named_parameters() if p.requires_grad and not TP.is_new(n_)],
              "new": [p for n_, p in model.named_parameters() if p.requires_grad and TP.is_new(n_)]}
    print(f"trainable: adapters {sum(p.numel() for p in groups['adapter']):,}, new "
          f"{sum(p.numel() for p in groups['new']):,} of {tot:,}", flush=True)
    tcls = getattr(trainers, cfg["trainer"]["name"])
    TP.patch_checkpoints(tcls, model)
    install_losses(tcls, a, model)
    step = None
    if a.resume:
        fs = glob.glob(os.path.join(a.out, "ckpts", "misc_step*.pt"))
        step = max(int(Path(x).stem.split("step")[-1]) for x in fs) if fs else None
    orig_init = tcls.init_models_and_more

    def init_models_and_more(self, **kw):
        orig_init(self, **kw)
        ids = {id(p) for p in self.master_params}
        assert all(id(p) in ids for g in groups.values() for p in g), "amp mode expected: master = model params"
        self.optimizer = torch.optim.AdamW([{"params": groups["adapter"], "lr": a.lr_adapter, "weight_decay": 0.0},
                                            {"params": groups["new"], "lr": a.lr_new, "weight_decay": 0.0}],
                                           betas=(0.9, 0.99))
        f = mix.lr_multiplier(a.schedule, a.warmup, a.steps, a.decay_start, a.decay_steps)
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, [f, f])
        self.lr_scheduler_config = {"name": "LambdaLR"}
        self.grad_clip = TP.GroupClip(groups, 1.0)

    tcls.init_models_and_more = init_models_and_more
    trainer = tcls({"denoiser": model}, ds, **copy.deepcopy(cfg["trainer"]["args"]), output_dir=a.out,
                   load_dir=a.out, step=step, wandb_run=wandb_run)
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
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if TP.trainable(k)}
    torch.save(sd, Path(a.out) / "pair512_final_raw.pt")
    if trainer.is_master:
        ema = trainer._master_params_to_state_dicts(trainer.ema_params[0])["denoiser"]
        ema = {k: v.detach().cpu() for k, v in ema.items()}
        torch.save(ema, Path(a.out) / f"pair512_final_ema{a.ema}.pt")
        model.load_state_dict(ema, strict=False)
        for p in ("hand", "obj"):
            torch.save(GL.export_slot(model, p), Path(a.out) / f"lora512_{p}_ema{a.ema}.pt")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
