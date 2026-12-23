"""Reprojection verifier for consensus-based registration: how well does each sampled shape explain its crop's mask?

For every pair and every seed, each part's sampled stage 1 latent is decoded to 64^3 occupancy and the occupied cells
are projected into that part's conditioning crop (the crop camera looks down the cube's axis: x_n = 2 g_x / (1 - g_z L),
y_n = -2 g_y / (1 - g_z L), independent of depth, as rho_head.point_feats). The silhouette is compared with the crop's
matte (alpha of renders_cond/<key>/view00.png): IoU, precision (projected pixels inside the mask) and recall (mask
pixels covered). The GT occupancy (decoded encoded latent) is scored the same way, as the ceiling.

    python reproject_samples.py --name dexycb --hand-root R --obj-root R --hand-geo 'glob' --obj-geo 'glob' \
        --seeds d0,d1,d2,d3 --keys keys.txt --out OUT [--res 128]
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.pair.ss_decoder import SSDecoder  # noqa: E402

SS_NAME = "ss_enc_conv3d_16l8_fp16_64_view"


def geo_L(pattern):
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(pattern))])
    kc = "key" if "key" in df.columns else df.columns[0]
    return dict(zip(df[kc], df["crop_L_n" if "crop_L_n" in df.columns else "L_n"].astype(float)))


def matte(path, res):
    a = np.asarray(Image.open(path).convert("RGBA"))[..., 3]
    return torch.from_numpy(np.asarray(Image.fromarray(a).resize((res, res), Image.BILINEAR)) > 127)


def silhouette(occ, L, res, sub=2):
    """occ (64,64,64) bool -> (res, res) bool silhouette in the crop image (each cell supersampled sub^3)."""
    idx = occ.nonzero().float()  # (n, 3) cell indices (i, j, k) <-> grid axes (x, y, z)
    if len(idx) == 0:
        return torch.zeros(res, res, dtype=torch.bool, device=occ.device)
    o = (torch.arange(sub, device=occ.device).float() + 0.5) / sub
    off = torch.stack(torch.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    g = (idx[:, None] + off[None]).reshape(-1, 3) / 64 - 0.5
    den = 1 - g[:, 2] * L
    u, v = 2 * g[:, 0] / den, -2 * g[:, 1] / den
    col = ((u + 1) / 2 * res).long().clamp(0, res - 1)
    row = ((v + 1) / 2 * res).long().clamp(0, res - 1)
    s = torch.zeros(res * res, device=occ.device)
    s[row * res + col] = 1
    s = s.reshape(1, 1, res, res)
    s = F.max_pool2d(s, 3, 1, 1)  # close one-pixel gaps between projected samples
    return s[0, 0] > 0


def scores(sil, m):
    i, u = (sil & m).sum().item(), (sil | m).sum().item()
    return {"iou": i / max(u, 1), "prec": i / max(sil.sum().item(), 1), "rec": i / max(m.sum().item(), 1),
            "area_ratio": sil.sum().item() / max(m.sum().item(), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("name", "hand_root", "obj_root", "hand_geo", "obj_geo", "seeds", "keys", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--decoder", default="/workspace/ss_dec.safetensors")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dec = SSDecoder.load(a.decoder).to(dev)
    roots = {"h": Path(a.hand_root), "o": Path(a.obj_root)}
    L = {"h": geo_L(a.hand_geo), "o": geo_L(a.obj_geo)}
    sdirs = [Path(d) / "val" for d in a.seeds.split(",")]
    keys = [k for k in Path(a.keys).read_text().split() if all((d / f"{k}.npz").exists() for d in sdirs)]
    rows = []
    with torch.no_grad():
        for n, k in enumerate(keys):
            zs = [np.load(d / f"{k}.npz") for d in sdirs]
            for p, part in (("h", "z_h"), ("o", "z_o")):
                mp = roots[p] / "val" / "renders_cond" / k / "view00.png"
                gp = roots[p] / "val" / "ss_latents" / SS_NAME / k / "view00.npz"
                if not mp.exists() or k not in L[p]:
                    continue
                m = matte(mp, a.res).to(dev)
                z = [torch.from_numpy(s[part].astype(np.float32)) for s in zs]
                tags = [f"seed{i}" for i in range(len(z))]
                if gp.exists():
                    z.append(torch.from_numpy(np.load(gp)["z"].astype(np.float32)))
                    tags.append("gt")
                occ = dec(torch.stack(z).to(dev)) > 0
                for t, oc in zip(tags, occ):
                    rows.append({"source": a.name, "key": k, "part": p, "sample": t,
                                 **scores(silhouette(oc, L[p][k], a.res), m)})
            if n % 100 == 0:
                print(f"{n + 1}/{len(keys)} {k}", flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_parquet(Path(a.out) / f"{a.name}_reproj.parquet")
    print(df.groupby(["part", df["sample"].str.startswith("seed")])[["iou", "prec", "rec"]].median().round(3), flush=True)


if __name__ == "__main__":
    main()
