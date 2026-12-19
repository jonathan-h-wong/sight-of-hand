"""Learned registration: the hand-object depth ratio rho = r_obj / r_hand from the two parts' stage 1 latents.

A part's crop is fixed by its 2D box up to its depth r, and a wrong r only scales the part about the camera centre, so
composing the two parts has one unknown: their relative slide along the camera rays, rho. Stage 1 without the
exchange does not depend on r, so its per-part latents (8 x 16^3 each, the ss64 VAE latent the decoder reads) can be
computed before rho is known; this head reads them and regresses log rho with an uncertainty (Gaussian NLL).

Geometry. Each latent cell has a crop-grid centre g; at unit depth its camera-frame position is
p = grid_to_cam(g, R, 1, L) (sight_of_hand.joint.exchange), the true position is r * p. With the hand at its own depth
as the unit, the hand's cells sit at p_h and the object's at rho * p_o: everything the head needs is r-free. Per cell
the geometry channels are the unit ray direction of p (in the hand crop's frame, so the input is invariant to where
the hand sits in the image) and log |p| (the cell's depth offset inside its cube); they are concatenated to the latent
as input channels and Fourier-embedded onto the tokens.

Model. Per part: a small 3D conv stem (16^3 -> 8^3 tokens, dim D) with its own weights; tokens of both parts plus a
learned part embedding and a CLS token go through a transformer encoder; the CLS output -> (mu, log sigma) of log rho.
~6M parameters at D = 256, 4 layers.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sight_of_hand.joint.exchange import grid_to_cam
from sight_of_hand.pair.exchange import cell_centres

RES = 16
LAT_CH = 8
GEO_CH = 4  # ray direction (3, hand-crop frame) + log |p|


def geometry(R, L, R_ref, res=RES):
    """Per-cell r-free geometry: R (B,3,3), L (B,) of a part's crop, R_ref (B,3,3) the hand crop's rotation ->
    (B, 4, res, res, res): unit ray direction in the reference crop frame, and log |p| (p at unit depth)."""
    B = R.shape[0]
    g = cell_centres(res, R.device, R.dtype)[None].expand(B, -1, -1)
    p = grid_to_cam(g, R, torch.ones(B, device=R.device, dtype=R.dtype), L)  # (B, N, 3) camera frame
    n = p.norm(dim=-1, keepdim=True)
    d = torch.einsum("bij,bnj->bni", R_ref, p / n)  # direction in the hand crop's frame
    out = torch.cat([d, n.log()], -1)  # (B, N, 4)
    return out.transpose(1, 2).reshape(B, GEO_CH, res, res, res)


def fourier(x, n_freq=6):
    """x (..., C) -> (..., C * 2 * n_freq + C)."""
    f = 2.0 ** torch.arange(n_freq, device=x.device, dtype=x.dtype) * math.pi
    y = x[..., None] * f
    return torch.cat([x, y.sin().flatten(-2), y.cos().flatten(-2)], -1)


class Stem(nn.Module):
    def __init__(self, dim):
        super().__init__()
        c = LAT_CH + GEO_CH
        self.net = nn.Sequential(
            nn.Conv3d(c, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv3d(64, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv3d(128, dim, 3, stride=2, padding=1))

    def forward(self, x):
        return self.net(x).flatten(2).transpose(1, 2)  # (B, 8^3, dim)


class RhoHead(nn.Module):
    def __init__(self, dim=256, depth=4, heads=8, n_freq=6):
        super().__init__()
        self.n_freq = n_freq
        self.stems = nn.ModuleList([Stem(dim), Stem(dim)])
        self.geo_proj = nn.Linear(GEO_CH * (2 * n_freq + 1), dim)
        self.part = nn.Parameter(torch.zeros(2, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        nn.init.trunc_normal_(self.part, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z_h, z_o, R_h, L_h, R_o, L_o):
        """z_* (B, 8, 16, 16, 16) stage 1 latents (exchange off); R_* (B,3,3), L_* (B,) crop records.
        -> mu, log_sigma of log rho, each (B,)."""
        toks = []
        for i, (z, R, L) in enumerate(((z_h, R_h, L_h), (z_o, R_o, L_o))):
            geo = geometry(R.float(), L.float(), R_h.float()).to(z.dtype)
            t = self.stems[i](torch.cat([z, geo], 1))
            gp = F.avg_pool3d(geo.float(), 2).flatten(2).transpose(1, 2)  # (B, 8^3, 4) at the token grid
            t = t + self.geo_proj(fourier(gp, self.n_freq)).to(t.dtype) + self.part[i].to(t.dtype)
            toks.append(t)
        x = torch.cat([self.cls.expand(z_h.shape[0], -1, -1).to(toks[0].dtype)] + toks, 1)
        y = self.out(self.norm(self.tf(x)[:, 0])).float()
        return y[:, 0], y[:, 1].clamp(-7.0, 1.0)


def nll(mu, log_sigma, y):
    return (0.5 * ((y - mu) / log_sigma.exp()) ** 2 + log_sigma).mean()
