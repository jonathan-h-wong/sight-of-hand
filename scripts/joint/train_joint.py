"""Joint flow training (spec, "Training"): Pixal3D stage 1 (LoRA) + the HaMeR flow head, one noise level per sample,
explicit geometry exchanged both ways with self-conditioning. GPU; run from a Pixal3D checkout (PX).

Model
  object   Pixal3D ss64 DiT, released weights + LoRA (r32), started from the object-only LoRA on the same box crops
           (--init-obj-lora, the "C1-box" run); per ProjectAttention block a zero-init hand_lora_A reads the C_HAND
           hand features appended to the proj tensor (sight_of_hand.joint.dit_patch).
  hand     HaMeR's decoder head with LoRA (r32) on its linears, zero-init x_t / t input and object-feature input
           (sight_of_hand.joint.hamer_head); image tokens cached by prep_joint.py. --init-hand: a phase 0 checkpoint.
Step (per sample one t ~ logitNormal(1, 1), Pixal3D's stage 1 schedule, shared by both modalities)
  x_t = (1 - t) x0 + (s_min + (1 - s_min) t) eps for the object latent and the normalized MANO state alike.
  pass 1 (no grad, exchange inputs zero): object v1 -> x0_o = x_t - t v1; hand x0_h.
  geometry: x0_h -> posed MANO in the camera frame -> per-token features in the object cube; x0_o -> the frozen
            decoder's 64^3 occupancy -> per-patch features on HaMeR's token grid (sight_of_hand.joint.exchange).
  pass 2: object velocity with the hand features, hand x0 with the object features. Gradients flow through pass 2
          only (stop-grad on pass 1).
  CFG: with probability p_uncond the object's image and hand features are dropped together (zeros = Pixal3D's
  negative condition). --p-xoff: each exchange path is also zeroed independently, as at the first sampling step.
Losses: Pixal3D's velocity MSE + lam_hand * (state MSE (normalized) + joint and vertex L2 in cm) + lam_pen * the mean
penetration depth (cm) of x0_h's vertices into the GT object (nearest of 2048 surface samples, normal sign, within 2 cm).
Checkpoints hold the trainable tensors only (LoRA factors, hand_lora_A, the head's x_t / object inputs).

    python train_joint.py --data /workspace/co --hand-dir /workspace/jh --stats state_stats.json --hamer /workspace/hamer \\
        --mano /workspace/data/mano/mano_v1_2/models --init-obj-lora c1box_ss.pt --out /workspace/out --steps 6000
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
from sight_of_hand.b0 import lora  # noqa: E402
from sight_of_hand.joint import dit_patch as DP  # noqa: E402
from sight_of_hand.joint import exchange as X  # noqa: E402
from sight_of_hand.joint import hamer_head as HH  # noqa: E402
from sight_of_hand.joint import hand as H  # noqa: E402

HEAD_LORA = r"^head\.transformer\..*|^head\.dec(pose|shape|cam)$"
HAND_KEYS = ("tokens", "state", "R_h", "r_h", "L_h", "left", "R_o", "r_o", "L_o", "obj_pts", "obj_nrm")


def trainable(name):
    return "lora_A" in name or "lora_B" in name or ".xt_in." in name or ".ctx_in." in name


def build_hand_flow(hamer, stats, rank, alpha):
    mp = dict(np.load(Path(hamer) / "mano_mean_params.npz"))
    _, head = HH.load_hamer(Path(hamer) / "hamer.ckpt", Path(hamer) / "mano_mean_params.npz", backbone=False)
    st = json.load(open(stats))
    flow = HH.HandFlowHead(mp, H.Normalizer(st["mean"], st["std"]))
    flow.head.load_state_dict(head.state_dict())
    lora.inject(flow, rank, alpha, include=HEAD_LORA, exclude=r"(?!)")
    return flow


def patch_dataset(hand_dir):
    from pixal3d.datasets import components
    orig = components.ViewImageConditionedMixin.get_instance
    hand_dir = Path(hand_dir)

    def get_instance(self, root, instance):
        pack = orig(self, root, instance)
        z = np.load(hand_dir / f"{instance}.npz")
        for k in HAND_KEYS:
            v = z[k]
            pack[f"jh_{k}"] = torch.from_numpy(np.asarray(v)) if v.ndim else torch.tensor(v.item())
        return pack

    components.ViewImageConditionedMixin.get_instance = get_instance


def patch_checkpoints(trainer_cls, model):
    orig = trainer_cls._master_params_to_state_dicts

    def to_sd(self, master_params):
        sds = orig(self, master_params)
        return {n: {k: v for k, v in sd.items() if trainable(k)} for n, sd in sds.items()}

    trainer_cls._master_params_to_state_dicts = to_sd
    full = model.load_state_dict

    def load(sd, strict=True):
        if sd and all(trainable(k) for k in sd):
            own = {k for k in model.state_dict() if trainable(k)}
            missing = own - set(sd)
            if missing:
                raise KeyError(f"checkpoint lacks {sorted(missing)[:5]}")
            return full(sd, strict=False)
        return full(sd, strict=strict)

    model.load_state_dict = load


def install_losses(trainer_cls, J):
    from easydict import EasyDict as edict
    mano, dec = J["mano"], J["decoder"]
    part1h, templ, faces = J["part1h"], J["template"], J["faces"]

    def training_losses(self, x_0, cond=None, **kw):
        hk = {k[3:]: kw.pop(k) for k in list(kw) if k.startswith("jh_")}
        kw.pop("view_idx", None)
        cam = self._extract_camera_info(kw)
        c, _ = self.encode_image_proj(cond, camera_angle_x=cam["camera_angle_x"], distance=cam["distance"],
                                      mesh_scale=cam["mesh_scale"], transform_matrix=cam.get("transform_matrix"))
        c = {"global": c["global"], "proj": c["proj"]}
        B, dev = x_0.shape[0], x_0.device
        model = self.training_models["denoiser"]
        flow = self.models["denoiser"].hand_flow
        t = self.sample_t(B).to(dev).float()
        noise = torch.randn_like(x_0)
        x_t = self.diffuse(x_0, t, noise=noise)
        target = self.get_v(x_0, noise, t)
        sig = self.sigma_min + (1 - self.sigma_min) * t
        hs_gt = hk["state"].float()
        h0 = flow.norm.norm(hs_gt)
        h_t = (1 - t)[:, None] * h0 + sig[:, None] * torch.randn_like(h0)
        tok = hk["tokens"].float()
        R_h, r_h, L_h, left = hk["R_h"].float(), hk["r_h"].float(), hk["L_h"].float(), hk["left"].bool()
        R_o, r_o, L_o = hk["R_o"].float(), hk["r_o"].float(), hk["L_o"].float()
        f = 256.0 / L_h
        K_h = torch.zeros(B, 3, 3, device=dev)
        K_h[:, 0, 0], K_h[:, 1, 1], K_h[:, 0, 2], K_h[:, 1, 2], K_h[:, 2, 2] = f, f, 128.0, 128.0, 1.0
        drop = torch.rand(B, device=dev) < self.p_uncond
        xoff_h = torch.rand(B, device=dev) < J["p_xoff"]
        xoff_o = torch.rand(B, device=dev) < J["p_xoff"]
        zero_h = torch.zeros(B, 16 ** 3, X.C_HAND, device=dev)
        with torch.no_grad():
            v1 = model(x_t, t * 1000, DP.drop(DP.with_hand(c, zero_h), drop))
            xo1 = x_t - t.view(-1, 1, 1, 1, 1) * v1.float()
            with torch.autocast("cuda", enabled=False):
                _, hs1 = flow.x0(tok, h_t, t, None, mano, L_h, r_h)
                hv1, hj1 = H.state_to_mesh(hs1.float(), mano, r_h)
                hvc = H.crop_to_camera(hv1, R_h, left)
                hf = X.hand_token_features(hvc, X.vertex_normals(hvc, faces), part1h, templ,
                                           X.token_centres(R_o, r_o, L_o))
                hf[xoff_h] = 0
                occ = dec(xo1.float())
                of = X.obj_patch_features(occ, R_o, r_o, L_o, R_h, left, r_h, K_h)
                of[xoff_o] = 0
        pred = model(x_t, t * 1000, DP.drop(DP.with_hand(c, hf), drop))
        terms = edict()
        terms["mse"] = F.mse_loss(pred.float(), target.float())
        with torch.autocast("cuda", enabled=False):
            hn, hs = flow.x0(tok, h_t, t, of, mano, L_h, r_h)
            v, j = H.state_to_mesh(hs, mano, r_h)
            vg, jg = H.state_to_mesh(hs_gt, mano, r_h)
            l_par = ((hn - h0) ** 2).mean()
            l_j = (j - jg).norm(dim=-1).mean() * 100
            l_v = (v - vg).norm(dim=-1).mean() * 100
            vc = H.crop_to_camera(v, R_h, left)
            d = torch.cdist(vc, hk["obj_pts"].float())
            dm, ix = d.min(-1)
            p = torch.gather(hk["obj_pts"].float(), 1, ix[..., None].expand(-1, -1, 3))
            n = torch.gather(hk["obj_nrm"].float(), 1, ix[..., None].expand(-1, -1, 3))
            sd = ((vc - p) * n).sum(-1)
            pen = (F.relu(-sd) * (dm < 0.02)).mean() * 100
        terms["hand_par"] = l_par
        terms["hand_j_mm"] = l_j.detach() * 10
        terms["hand_v_mm"] = l_v.detach() * 10
        terms["pen_cm"] = pen
        with torch.no_grad():
            terms["hand_j_mm_pass1"] = (hj1 - jg).norm(dim=-1).mean() * 1000
        terms["loss"] = terms["mse"] + J["lam_hand"] * (l_par + l_j + l_v) + J["lam_pen"] * pen
        if not J.get("checked"):  # once: name the trainable tensors outside the loss graph (they would get no grad)
            J["checked"] = True
            named = [(n_, p_) for n_, p_ in self.models["denoiser"].named_parameters() if p_.requires_grad]
            gr = torch.autograd.grad(terms["loss"], [p_ for _, p_ in named], retain_graph=True, allow_unused=True)
            miss = [n_ for (n_, _), g_ in zip(named, gr) if g_ is None]
            print(f"[grad check] {len(miss)} of {len(named)} trainable tensors outside the loss graph: {miss[:12]}",
                  flush=True)
            J["unused"] = [p_ for (n_, p_), g_ in zip(named, gr) if g_ is None]
        if J.get("unused"):  # keep them in the graph with a zero contribution (Pixal3D's step needs every grad)
            terms["loss"] = terms["loss"] + 0.0 * sum(p_.sum() for p_ in J["unused"])
        mse_i = np.array([F.mse_loss(pred[i].float(), target[i].float()).item() for i in range(B)])
        hj_i = (j - jg).norm(dim=-1).mean(-1).detach().cpu().numpy() * 1000
        tb = np.digitize(t.cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for i in range(10):
            if (tb == i).sum():
                terms[f"bin_{i}"] = {"mse": mse_i[tb == i].mean(), "hand_j_mm": hj_i[tb == i].mean()}
        return terms, {}

    trainer_cls.training_losses = training_losses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="object box-crop encoding root (holds train/)")
    ap.add_argument("--hand-dir", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--hamer", required=True)
    ap.add_argument("--mano", required=True)
    ap.add_argument("--init-obj-lora")
    ap.add_argument("--init-hand", help="phase 0 hand checkpoint (train_hand.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--batch-split", type=int)
    ap.add_argument("--lam-hand", type=float, default=0.1)
    ap.add_argument("--lam-pen", type=float, default=0.1)
    ap.add_argument("--p-xoff", type=float, default=0.1)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="sight-of-hand-b0")
    ap.add_argument("--run-name", default="joint_v1")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    import train_b0 as TB
    px = os.environ.get("PX", ".")
    sys.path.insert(0, px)
    from pixal3d import datasets, models, trainers
    targs = argparse.Namespace(stage="ss64", lr=a.lr, ema=a.ema, steps=a.steps, batch=a.batch, batch_split=a.batch_split,
                               save_every=a.save_every, log_every=a.log_every, workers=a.workers, image_size=None,
                               dino_size=None, grad_ckpt=False, rank=a.rank, alpha=a.alpha, data=a.data)
    cfg = TB.build_cfg(targs, px)
    cfg["joint"] = {k: v for k, v in vars(a).items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(Path(a.out) / "config.json", "w"), indent=1)
    root = Path(a.data) / "train"
    roots = {"dexycb": {"render_cond": str(root / "renders_cond"),
                        **{k: str(root / v) for k, v in TB.STAGES["ss64"]["roots"].items()}}}
    patch_dataset(a.hand_dir)
    ds = getattr(datasets, cfg["dataset"]["name"])(json.dumps(roots), **cfg["dataset"]["args"])
    have = {p.stem for p in Path(a.hand_dir).glob("*.npz")}
    ds.instances = [x for x in ds.instances if x[1] in have]
    if hasattr(ds, "loads"):
        ds.loads = [ds.loads[0]] * len(ds.instances)
    print(f"dataset: {len(ds)} samples with hand data", flush=True)

    wandb_run = None
    if a.wandb:
        import wandb
        wandb_run = wandb.init(project=a.wandb_project, name=a.run_name, config=cfg, dir=a.out, resume="allow",
                               id=a.run_name)
    mcfg = cfg["models"]["denoiser"]
    model = getattr(models, mcfg["name"])(**mcfg["args"]).cuda()
    TB.load_released(model, TB.STAGES["ss64"]["weights"])
    lora.inject(model, a.rank, a.alpha)
    if a.init_obj_lora:
        lora.load_lora(model, torch.load(a.init_obj_lora, map_location="cuda"))
        print(f"object LoRA from {a.init_obj_lora}", flush=True)
    nh = DP.add_hand_linears(model)
    DP.install()
    flow = build_hand_flow(a.hamer, a.stats, a.rank, a.alpha).cuda()
    if a.init_hand:
        sd = torch.load(a.init_hand, map_location="cuda")
        flow.load_state_dict({k: v for k, v in sd.items()}, strict=False)
        print(f"hand head from {a.init_hand} ({len(sd)} tensors)", flush=True)
    model.hand_flow = flow
    for n_, p in model.named_parameters():
        p.requires_grad = trainable(n_)
    tot = sum(p.numel() for p in model.parameters())
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{nh} hand linears; trainable {trn:,} of {tot:,}", flush=True)
    tcls = getattr(trainers, cfg["trainer"]["name"])
    patch_checkpoints(tcls, model)
    mano = H.ManoR(a.mano, "right").cuda()
    J = {"mano": mano, "decoder": TB.load_frozen("TencentARC/Pixal3D/ckpts/ss_dec_conv3d_16l8_fp16"),
         "part1h": X.mano_part_onehot(mano.weights), "template": mano.v_template,
         "faces": torch.as_tensor(mano.faces, device="cuda"), "lam_hand": a.lam_hand, "lam_pen": a.lam_pen,
         "p_xoff": a.p_xoff}
    install_losses(tcls, J)
    step = None
    if a.resume:
        import glob
        fs = glob.glob(os.path.join(a.out, "ckpts", "misc_step*.pt"))
        step = max(int(Path(x).stem.split("step")[-1]) for x in fs) if fs else None
    trainer = tcls({"denoiser": model}, ds, **copy.deepcopy(cfg["trainer"]["args"]), output_dir=a.out, load_dir=a.out,
                   step=step, wandb_run=wandb_run)
    if trainer.is_master and trainer.writer is None:
        class _W:
            def close(self):
                pass

            def add_scalar(self, *a, **k):
                pass
        trainer.writer = _W()
    trainer.run()
    trainer.save(non_blocking=False)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if trainable(k)}
    torch.save(sd, Path(a.out) / "joint_final_raw.pt")
    if trainer.is_master:
        ema = trainer._master_params_to_state_dicts(trainer.ema_params[0])["denoiser"]
        torch.save({k: v.detach().cpu() for k, v in ema.items()}, Path(a.out) / f"joint_final_ema{a.ema}.pt")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
