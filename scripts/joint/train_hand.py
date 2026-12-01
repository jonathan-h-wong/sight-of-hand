"""Phase 0 of the joint flow (spec, "Training: Phases"): the HaMeR flow head alone, on GT MANO, no object exchange.
GPU, light (no Pixal3D): the image tokens are cached by prep_joint.py.

Trains HandFlowHead (sight_of_hand.joint.hamer_head; LoRA r32 on HaMeR's decoder linears + the zero-init x_t / t input)
with Pixal3D's stage 1 noise schedule (t ~ logitNormal(1, 1)) and the joint loss's hand terms (normalized state MSE,
joint and vertex L2 in cm, penetration into the GT object within 2 cm). Then evaluates on val against the GT:
  hamer      the released HaMeR (the head at initialization): rung (a)'s hand
  flow       Euler sampling from noise on the object sampler's grid (12 steps, rescale_t 5), the final x0_hat
  flow_k     the mean of --k-samples flow samples' joints (how far the flow sits from its conditional mean)
MPJPE / PA-MPJPE (mm, 21 joints, crop frame) and the hand-mesh F@2 / F@5 against the GT hand surface, by occlusion
bin when --meta gives one.

    python train_hand.py --train /workspace/jh_train --val /workspace/jh_val --stats state_stats.json \\
        --hamer /workspace/hamer --mano .../mano_v1_2/models --out /workspace/out --steps 20000
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "joint"))
from sight_of_hand.joint import hand as H  # noqa: E402
from train_joint import HAND_KEYS, build_hand_flow, trainable  # noqa: E402


class HandSet(torch.utils.data.Dataset):
    def __init__(self, d, keys=None):
        self.files = sorted(Path(d).glob("*.npz"))
        if keys is not None:
            self.files = [f for f in self.files if f.stem in keys]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        out = {k: torch.from_numpy(np.asarray(z[k])) if np.asarray(z[k]).ndim else torch.tensor(z[k].item())
               for k in HAND_KEYS + ("hamer_state",)}
        out["key"] = self.files[i].stem
        return out


def t_grid(steps=12, rescale_t=5.0):
    s = np.linspace(1, 0, steps + 1)
    s = rescale_t * s / (1 + (rescale_t - 1) * s)
    return list(zip(s[:-1], s[1:]))


def hand_losses(hn, hs, h0, hs_gt, b, mano, r_h):
    v, j = H.state_to_mesh(hs, mano, r_h)
    vg, jg = H.state_to_mesh(hs_gt, mano, r_h)
    l_par = ((hn - h0) ** 2).mean()
    l_j = (j - jg).norm(dim=-1).mean() * 100
    l_v = (v - vg).norm(dim=-1).mean() * 100
    vc = H.crop_to_camera(v, b["R_h"], b["left"])
    d = torch.cdist(vc, b["obj_pts"])
    dm, ix = d.min(-1)
    p = torch.gather(b["obj_pts"], 1, ix[..., None].expand(-1, -1, 3))
    n = torch.gather(b["obj_nrm"], 1, ix[..., None].expand(-1, -1, 3))
    pen = (torch.relu(-((vc - p) * n).sum(-1)) * (dm < 0.02)).mean() * 100
    return l_par, l_j, l_v, pen, (j - jg).norm(dim=-1).mean(-1)


@torch.no_grad()
def sample(flow, b, mano, steps=12, rescale_t=5.0, seed=0, sigma_min=1e-5):
    B = b["tokens"].shape[0]
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(B, H.STATE_DIM, device="cuda", generator=g)
    hs = None
    for t, tp in t_grid(steps, rescale_t):
        tt = torch.full((B,), float(t), device="cuda")
        hn, hs = flow.x0(b["tokens"], x, tt, None, mano, b["L_h"], b["r_h"])
        v = (x - hn) / max(t, 1e-6)  # x_t = (1 - t) x0 + t eps -> v = eps - x0 = (x_t - x0) / t
        x = x - (t - tp) * v
    return hs


def to_dev(b):
    return {k: (v.cuda().float() if torch.is_tensor(v) and v.dtype != torch.bool else v.cuda() if torch.is_tensor(v)
                else v) for k, v in b.items()}


def evaluate(flow, val, mano, k_samples=4, bs=64, faces=None):
    from scipy.spatial import cKDTree
    rows = []
    dl = torch.utils.data.DataLoader(val, batch_size=bs, num_workers=8)
    for b in dl:
        b = to_dev(b)
        r_h = b["r_h"]
        _, jg = H.state_to_mesh(b["state"], mano, r_h)
        vg, _ = H.state_to_mesh(b["state"], mano, r_h)
        preds = {"hamer": b["hamer_state"]}
        samp = [sample(flow, b, mano, seed=s) for s in range(k_samples)]
        preds["flow"] = samp[0]
        out = {}
        for name, st in preds.items():
            v, j = H.state_to_mesh(st, mano, r_h)
            out[name] = (v, j)
        jk = torch.stack([H.state_to_mesh(s, mano, r_h)[1] for s in samp]).mean(0)
        for i, key in enumerate(b["key"]):
            r = {"key": key}
            for name, (v, j) in list(out.items()) + [("flow_k", (None, jk))]:
                r[f"{name}/mpjpe"] = float(H.mpjpe(j[i:i + 1], jg[i:i + 1])[0] * 1000)
                r[f"{name}/pa_mpjpe"] = float(H.pa_mpjpe(j[i:i + 1], jg[i:i + 1])[0] * 1000)
                if v is not None and faces is not None:
                    import trimesh
                    pa = trimesh.sample.sample_surface(trimesh.Trimesh(v[i].cpu().numpy(), faces, process=False), 20000, seed=0)[0]
                    gb = trimesh.sample.sample_surface(trimesh.Trimesh(vg[i].cpu().numpy(), faces, process=False), 20000, seed=1)[0]
                    d1, d2 = cKDTree(gb).query(pa)[0] * 1000, cKDTree(pa).query(gb)[0] * 1000
                    for tau in (2, 5):
                        p, rr = (d1 <= tau).mean(), (d2 <= tau).mean()
                        r[f"{name}/f@{tau}"] = float(2 * p * rr / (p + rr)) if p + rr > 0 else 0.0
            rows.append(r)
    import pandas as pd
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--hamer", required=True)
    ap.add_argument("--mano", required=True)
    ap.add_argument("--meta", help="val meta parquet with occ_bin, for the by-bin table")
    ap.add_argument("--eval-keys")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lam-pen", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--run-name", default="hand_phase0")
    a = ap.parse_args()
    torch.manual_seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mano = H.ManoR(a.mano, "right").cuda()
    flow = build_hand_flow(a.hamer, a.stats, a.rank, a.alpha).cuda()
    for n, p in flow.named_parameters():
        p.requires_grad = trainable("hand_flow." + n)
    params = [p for p in flow.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params):,}", flush=True)
    tr = HandSet(a.train)
    keys = set(Path(a.eval_keys).read_text().split()) if a.eval_keys else None
    va = HandSet(a.val, keys)
    print(f"train {len(tr)}, val {len(va)}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project="sight-of-hand-b0", name=a.run_name, id=a.run_name, resume="allow", dir=str(out),
                         config=vars(a))
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=12, drop_last=True,
                                     persistent_workers=True)
    it = iter(dl)
    t0 = time.time()
    faces = mano.faces
    for step in range(1, a.steps + 1):
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl)
            b = next(it)
        b = to_dev(b)
        B = b["tokens"].shape[0]
        t = torch.sigmoid(torch.randn(B, device="cuda") + 1.0)
        h0 = flow.norm.norm(b["state"])
        h_t = (1 - t)[:, None] * h0 + t[:, None] * torch.randn_like(h0)
        hn, hs = flow.x0(b["tokens"], h_t, t, None, mano, b["L_h"], b["r_h"])
        l_par, l_j, l_v, pen, _ = hand_losses(hn, hs, h0, b["state"], b, mano, b["r_h"])
        loss = l_par + l_j + l_v + a.lam_pen * pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0:
            m = {"loss": loss.item(), "par": l_par.item(), "j_mm": l_j.item() * 10, "v_mm": l_v.item() * 10,
                 "pen_cm": pen.item(), "lr": sched.get_last_lr()[0]}
            print(f"step {step}/{a.steps} " + " ".join(f"{k} {v:.4g}" for k, v in m.items())
                  + f" {time.time() - t0:.0f}s", flush=True)
            if run:
                run.log(m, step=step)
        if step % a.eval_every == 0 or step == a.steps:
            sd = {k: v.detach().cpu() for k, v in flow.state_dict().items() if trainable("hand_flow." + k)}
            torch.save(sd, out / f"hand_step{step}.pt")
            flow.eval()
            df = evaluate(flow, va, mano, a.k_samples, faces=faces if step == a.steps else None)
            flow.train()
            df.to_parquet(out / f"eval_{step}.parquet")
            s = df.drop(columns="key").mean().round(2).to_dict()
            print(f"eval step {step}: {json.dumps(s)}", flush=True)
            if run:
                run.log({f"val/{k}": v for k, v in s.items()}, step=step)
            if a.meta:
                import pandas as pd
                mt = pd.read_parquet(a.meta)[["key", "occ_bin"]] if "occ_bin" in pd.read_parquet(a.meta) else None
                if mt is not None:
                    g = df.merge(mt, on="key").groupby("occ_bin")[[c for c in df.columns if "mpjpe" in c]].mean()
                    print(g.round(2).to_string(), flush=True)
    torch.save({k: v.detach().cpu() for k, v in flow.state_dict().items() if trainable("hand_flow." + k)},
               out / "hand_final.pt")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
