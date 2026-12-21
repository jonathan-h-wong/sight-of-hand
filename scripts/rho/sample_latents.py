"""Sampled stage 1 latents for training the learned-registration head on what it reads at test time. GPU (H100).

At test time the head (sight_of_hand.pair.rho_head) reads the two parts' stage 1 latents sampled with the exchange off
(eval_pair.py --obj-depth learned: sample_free(..., [HAND, OBJ])), not the encoded GT latents it was trained on. On
contact frames the head's error roughly doubles between the two (docs/learned_registration.md). This writes sampled
latents for encoded training / val pairs so train_rho.py can train and validate on them.

Inputs   per part, an extracted box-crop encoding root (<root>/<split>/renders_cond/<key>/{view00.png,transforms.json}:
         the RGBA crop and camera the stage 1 condition is computed from), the paired checkpoint (--pair).
Sampling the eval's sampler (12 Euler steps, CFG 7.5, rescale 0.7, guidance interval), exchange off, per-pair noise
         seeded by the key (seed = crc32(key) + --seed), --batch pairs per forward.
Output   <out>/<split>/<key>.npz: z_h, z_o (8 x 16^3, float16), seed. Resumable (existing keys are skipped).

    python sample_latents.py --hand-root /w/h --obj-root /w/o --split train --pair pair.pt --limit 3000 --out /w/s
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "b0"))
sys.path.insert(0, str(ROOT / "scripts" / "pair"))
from sight_of_hand.b0 import geometry as G  # noqa: E402
from sight_of_hand.pair import HAND, OBJ  # noqa: E402
from sight_of_hand.pair import exchange as X  # noqa: E402
from sight_of_hand.pair import gated_lora as GL  # noqa: E402


def cond_image(d):
    """renders_cond/<key> -> (premultiplied RGB PIL image, camera_angle_x, mesh_scale), as eval_pair's crops."""
    im = np.asarray(Image.open(d / "view00.png").convert("RGBA")).astype(np.float32)
    tr = json.loads((d / "transforms.json").read_text())
    rgb = (im[..., :3] * (im[..., 3:] / 255.0)).astype(np.uint8)
    return Image.fromarray(rgb), float(tr["camera_angle_x"]), float(tr["mesh_scale"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-root", required=True)
    ap.add_argument("--obj-root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--keys", help="optional key list file (default: every key with both parts' renders)")
    ap.add_argument("--limit", type=int, default=0, help="keep this many keys (a seeded random subset)")
    ap.add_argument("--batch", type=int, default=16, help="pairs per sampler forward")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--xrank", type=int, default=128)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from eval_b0 import build_pipeline
    from eval_pair import sample_free
    torch.set_grad_enabled(False)

    rh, ro = Path(a.hand_root) / a.split / "renders_cond", Path(a.obj_root) / a.split / "renders_cond"
    keys = sorted(p.name for p in rh.iterdir() if (p / "view00.png").exists() and (ro / p.name / "view00.png").exists())
    if a.keys:
        want = set(Path(a.keys).read_text().split())
        keys = [k for k in keys if k in want]
    if a.limit and len(keys) > a.limit:
        keys = sorted(np.random.default_rng(a.seed).choice(keys, a.limit, replace=False).tolist())
    out = Path(a.out) / a.split
    out.mkdir(parents=True, exist_ok=True)
    todo = [k for k in keys if not (out / f"{k}.npz").exists()]
    print(f"{a.split}: {len(keys)} pairs with both renders, {len(todo)} to sample", flush=True)

    pipe = build_pipeline(argparse.Namespace(lora_ss=None, lora_512=None, lora_1024=None, rank=a.rank, alpha=a.alpha))
    fm = pipe.models["sparse_structure_flow_model"]
    smp, sp = pipe.sparse_structure_sampler, pipe.sparse_structure_sampler_params
    GL.inject(fm, a.rank, a.alpha)
    GL.add_part_embedding(fm)
    X.install(fm, every=a.every, rank=a.xrank)
    sd = torch.load(a.pair, map_location="cuda")
    own = {k for k in fm.state_dict() if "lora_A" in k or "lora_B" in k or "pair_" in k}
    miss = own - set(sd)
    if miss:
        raise KeyError(f"pair checkpoint lacks {sorted(miss)[:5]}")
    fm.load_state_dict(sd, strict=False)
    fm.to("cuda")

    t0, done = time.time(), 0
    for s in range(0, len(todo), a.batch):
        ks = todo[s:s + a.batch]
        conds, labels, noise, seeds = [], [], [], []
        for k in ks:
            sk = (zlib.crc32(k.encode()) + a.seed) % 2 ** 31
            seeds.append(sk)
            g = torch.Generator(device="cuda").manual_seed(sk)
            for root, lab in ((rh, HAND), (ro, OBJ)):
                im, cax, ms = cond_image(root / k)
                conds.append(pipe.get_proj_cond_ss([im], camera_angle_x=cax, distance=G.D_N, mesh_scale=ms))
                labels.append(lab)
                noise.append(torch.randn(1, fm.in_channels, *[fm.resolution] * 3, device="cuda", generator=g))
        x = sample_free(fm, smp, sp, conds, labels, 0, noise=torch.cat(noise)).float().cpu().numpy()
        for i, k in enumerate(ks):
            np.savez(out / f"{k}.npz", z_h=x[2 * i].astype(np.float16), z_o=x[2 * i + 1].astype(np.float16),
                     seed=seeds[i])
        done += len(ks)
        if (s // a.batch) % 10 == 0:
            el = time.time() - t0
            print(f"{done}/{len(todo)} pairs, {done / el:.2f} pairs/s, eta {(len(todo) - done) / max(done / el, 1e-9) / 60:.0f} min",
                  flush=True)
    print(f"done: {done} pairs in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
