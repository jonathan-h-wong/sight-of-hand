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
import torch.utils.checkpoint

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


# ---------------------------------------------------------------------------------------------------------------
# v2: per-part self-attention, global self-attention (coarse rho), then a plane sweep of hand -> object
# cross-attention with relative 3D position (fine rho).
# ---------------------------------------------------------------------------------------------------------------

def token_positions(R, L, R_ref, res=RES // 2):
    """Token-centre positions at unit depth, in the reference (hand) crop's frame: (B, res^3, 3)."""
    B = R.shape[0]
    g = cell_centres(res, R.device, R.dtype)[None].expand(B, -1, -1)
    p = grid_to_cam(g, R, torch.ones(B, device=R.device, dtype=R.dtype), L)
    return torch.einsum("bij,bnj->bni", R_ref, p)


class Rope3D(nn.Module):
    """Rotary encoding of 3D positions, one frequency band per head (log-spaced over all heads), so q . k of a hand
    token at p_h and an object token at rho p_o depends on p_h - rho p_o only. Positions are in units of the hand's
    depth (1% of depth ~ 5 mm at 0.5 m). The last head_dim - 6 * n_per_head dims of each head are not rotated."""

    def __init__(self, heads, head_dim, lam_min=0.004, lam_max=2.0):
        super().__init__()
        self.n = head_dim // 6  # frequencies per head per axis
        lam = torch.logspace(math.log10(lam_min), math.log10(lam_max), heads * self.n).view(heads, self.n)
        self.register_buffer("omega", 2 * math.pi / lam, persistent=False)  # (H, n)
        self.rot = 6 * self.n

    def angles(self, pos):
        """pos (..., N, 3) -> (..., H, N, 3n): per head, axis-major angles."""
        a = pos[..., None, :, :, None] * self.omega[:, None, None, :]  # (..., H, N, 3, n)
        return a.flatten(-2)

    def apply(self, x, ang):
        """x (..., H, N, Dh), ang (..., H, N, 3n) broadcastable."""
        xr, xp = x[..., :self.rot], x[..., self.rot:]
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
        c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        r = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
        return torch.cat([r, xp.expand(*r.shape[:-1], -1)], -1)


class SweepCross(nn.Module):
    """Pre-norm cross-attention block (queries: hand tokens; keys/values: object tokens) with 3D RoPE."""

    def __init__(self, dim, heads, rope):
        super().__init__()
        self.h, self.dh, self.rope = heads, dim // heads, rope
        self.nq, self.nk = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def heads(self, x):
        return x.unflatten(-1, (self.h, self.dh)).transpose(-2, -3)  # (..., H, N, Dh)

    def forward(self, xh, xo, ang_h, ang_o):
        """xh (B, [K,] Nh, D) hand tokens (per candidate after the first block); xo (B, No, D); ang_h (B, H, Nh, .);
        ang_o (B, K, H, No, .) object angles at each candidate rho. -> (B, K, Nh, D)."""
        B, K = ang_o.shape[:2]
        q = self.rope.apply(self.heads(self.q(self.nq(xh))), ang_h if xh.dim() == 3 else ang_h[:, None])
        if q.dim() == 4:
            q = q[:, None].expand(-1, K, -1, -1, -1)
        xo_n = self.nk(xo)
        k = self.rope.apply(self.heads(self.k(xo_n))[:, None], ang_o)  # (B, K, H, No, Dh)
        v = self.heads(self.v(xo_n))[:, None].expand(-1, K, -1, -1, -1)
        sh = q.shape  # fold (B, K) so the fused (flash / memory-efficient) kernels apply; 5D inputs fall back to math
        q, k, v = (t.expand(sh).reshape(B * K, *sh[2:]) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v).view(sh).transpose(-2, -3).flatten(-2)  # (B, K, Nh, D)
        x = (xh if xh.dim() == 4 else xh[:, None]) + self.o(a)
        return x + self.mlp(self.n2(x))


class RhoHeadV2(nn.Module):
    """Stems as v1 (8^3 tokens per part) -> `depth_self` self-attention layers within each part (shared weights, part
    embedding) -> `depth_joint` global self-attention layers over both parts + CLS -> coarse (mu0, log sigma0).
    Plane sweep: K candidates log rho_k = c + linspace(-half, half, K) around a centre c (mu0 at test time); the
    object's token positions become rho_k p_o, the hand's stay p_h (hand depth = 1), and `depth_cross` hand -> object
    cross-attention blocks with relative 3D RoPE score each candidate (mean-pooled hand tokens -> logit). Fine
    log rho = soft-argmax over the candidates; sigma from the softmax spread times a learned scale."""

    def __init__(self, dim=256, heads=8, depth_self=2, depth_joint=2, depth_cross=2, K=31, half=0.15, n_freq=6):
        super().__init__()
        self.n_freq, self.K, self.half = n_freq, K, half
        self.stems = nn.ModuleList([Stem(dim), Stem(dim)])
        self.geo_proj = nn.Linear(GEO_CH * (2 * n_freq + 1), dim)
        self.part = nn.Parameter(torch.zeros(2, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))

        def enc(d):
            layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True,
                                               norm_first=True)
            return nn.TransformerEncoder(layer, d, enable_nested_tensor=False)

        self.self_tf, self.joint_tf = enc(depth_self), enc(depth_joint)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        self.rope = Rope3D(heads, dim // heads)
        self.cross = nn.ModuleList([SweepCross(dim, heads, self.rope) for _ in range(depth_cross)])
        self.score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.sig_scale = nn.Parameter(torch.zeros(()))
        for t in (self.part, self.cls):
            nn.init.trunc_normal_(t, std=0.02)
        for m in (self.out[-1], self.score[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def offsets(self, device):
        return torch.linspace(-self.half, self.half, self.K, device=device)

    def forward(self, z_h, z_o, R_h, L_h, R_o, L_o, center=None, return_all=False):
        B = z_h.shape[0]
        toks, pos = [], []
        for i, (z, R, L) in enumerate(((z_h, R_h, L_h), (z_o, R_o, L_o))):
            geo = geometry(R.float(), L.float(), R_h.float()).to(z.dtype)
            t = self.stems[i](torch.cat([z, geo], 1))
            gp = F.avg_pool3d(geo.float(), 2).flatten(2).transpose(1, 2)
            t = t + self.geo_proj(fourier(gp, self.n_freq)).to(t.dtype) + self.part[i].to(t.dtype)
            toks.append(self.self_tf(t))
            pos.append(token_positions(R.float(), L.float(), R_h.float()))
        n = toks[0].shape[1]
        x = self.joint_tf(torch.cat([self.cls.expand(B, -1, -1).to(toks[0].dtype)] + toks, 1))
        y0 = self.out(self.norm(x[:, 0])).float()
        mu0, ls0 = y0[:, 0], y0[:, 1].clamp(-7.0, 1.0)
        xh, xo = x[:, 1:1 + n], x[:, 1 + n:]
        c = mu0.detach() if center is None else center
        lr = c[:, None] + self.offsets(z_h.device)[None]  # (B, K) candidate log rho
        ang_h = self.rope.angles(pos[0])  # (B, H, N, 3n)
        ang_o = self.rope.angles(pos[1][:, None] * lr.exp()[..., None, None])  # (B, K, H, N, 3n)
        for blk in self.cross:
            if self.training and torch.is_grad_enabled():
                xh = torch.utils.checkpoint.checkpoint(blk, xh, xo, ang_h, ang_o, use_reentrant=False)
            else:
                xh = blk(xh, xo, ang_h, ang_o)
        logits = self.score(xh.mean(-2)).squeeze(-1).float()  # (B, K)
        p = logits.softmax(-1)
        mu = (p * lr).sum(-1)
        var = (p * (lr - mu[:, None]) ** 2).sum(-1)
        ls = (0.5 * (var + 1e-6).log() + self.sig_scale).clamp(-7.0, 1.0)
        if return_all:
            return {"mu": mu, "ls": ls, "mu0": mu0, "ls0": ls0, "logits": logits, "lr": lr}
        return mu, ls


def sweep_ce(logits, lr, y):
    """Cross-entropy against the two-hot target: y linearly split between its neighbouring candidates (clamped to the
    window). logits, lr (B, K); y (B,)."""
    K = lr.shape[1]
    step = lr[:, 1] - lr[:, 0]
    f = ((y - lr[:, 0]) / step).clamp(0, K - 1 - 1e-4)
    i0 = f.floor().long()
    w1 = f - i0
    tgt = torch.zeros_like(logits)
    tgt.scatter_(1, i0[:, None], (1 - w1)[:, None])
    tgt.scatter_add_(1, (i0 + 1).clamp(max=K - 1)[:, None], w1[:, None])
    return -(tgt * logits.log_softmax(-1)).sum(-1).mean()


def build_head(args):
    """Construct the head a checkpoint's args describe (v1 when no arch is recorded)."""
    if args.get("arch") == "v6":
        return RhoHeadV6(dim=args["dim"], depth_self=args["depth_self"], depth_joint=args["depth_joint"],
                         depth_cross=args["depth_cross"], K=args["sweep_k"], half=args["sweep_half"],
                         n_pt=args.get("gap_pts", 384), cap=args.get("gap_cap", 4.0), thr=args.get("contact_thr", 1.0))
    if args.get("arch") == "v5":
        return RhoHeadV5(dim=args["dim"], depth_self=args["depth_self"], depth_joint=args["depth_joint"],
                         depth_cross=args["depth_cross"], K=args["sweep_k"], half=args["sweep_half"],
                         K_fine=args.get("fine_k", 33), half_fine=args.get("fine_half", 0.04),
                         n_sel=args.get("fine_sel", 256), img_dim=1024 if args.get("img_feats") else 0)
    if args.get("arch") == "v4":
        return RhoHeadV4(dim=args["dim"], depth_self=args["depth_self"], depth_joint=args["depth_joint"],
                         depth_cross=args["depth_cross"], K=args["sweep_k"], half=args["sweep_half"],
                         K_fine=args.get("fine_k", 33), half_fine=args.get("fine_half", 0.04),
                         n_sel=args.get("fine_sel", 384))
    if args.get("arch") == "v3b":
        return RhoHeadV3b(dim=args["dim"], depth_self=args["depth_self"], depth_joint=args["depth_joint"],
                          depth_cross=args["depth_cross"], K=args["sweep_k"], half=args["sweep_half"],
                          K_loc=args.get("sweep_k_loc", 15), half_loc=args.get("sweep_half_loc", 0.04))
    if args.get("arch") == "v3":
        return RhoHeadV3(dim=args["dim"], depth_self=args["depth_self"], depth_joint=args["depth_joint"],
                         step=args.get("loop_step", 0.1))
    if args.get("arch", "v1") == "v2":
        return RhoHeadV2(dim=args["dim"], depth_self=args["depth_self"], depth_joint=args["depth_joint"],
                         depth_cross=args["depth_cross"], K=args["sweep_k"], half=args["sweep_half"])
    return RhoHead(dim=args["dim"], depth=args["depth"])


# ---------------------------------------------------------------------------------------------------------------
# v3: looped refinement. The v2 encoder gives hand + object tokens and a coarse rho_0; then one weight-shared block is
# applied T times. Each loop places the object tokens at the current rho (3D RoPE self-attention over both parts),
# cross-attends to the two crops' image tokens (frozen DINOv2, re-read every loop as an anchor, LoopMap-style), and
# predicts a correction: log rho_{t+1} = sg(log rho_t) + 0.1 tanh(delta). The encoder tokens are re-injected each
# loop. Trained unrolled with a likelihood loss at every loop, so it learns to correct its own estimates.
# ---------------------------------------------------------------------------------------------------------------

IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


def patch_rays(fov, R, R_ref, g):
    """Unit ray directions of a g x g patch grid of a crop image, in the hand crop's frame: (B, g*g, 3). The crop
    camera is OpenCV-like (x right, y down, z forward) with the cube centre on its axis; fov (B,) its horizontal FoV;
    camera-frame direction p = R^T q as in grid_to_cam."""
    B = R.shape[0]
    c = (torch.arange(g, device=R.device, dtype=R.dtype) + 0.5) / g * 2 - 1
    v, u = torch.meshgrid(c, c, indexing="ij")
    t = (fov / 2).tan().view(B, 1, 1)
    q = torch.stack([u[None] * t, v[None] * t, torch.ones_like(u)[None].expand(B, -1, -1)], -1).reshape(B, -1, 3)
    p = torch.einsum("bnc,bcd->bnd", q, R)
    p = p / p.norm(dim=-1, keepdim=True)
    return torch.einsum("bij,bnj->bni", R_ref, p)


class FrozenDino:
    """Frozen DINOv2 ViT-S/14 patch features, kept out of the module tree (not trained, not saved)."""

    def __init__(self, name="dinov2_vits14"):
        self.name, self.net = name, None

    def __call__(self, img):
        """img (B, 3, S, S) uint8 -> (B, (S/14)^2, 384)."""
        if self.net is None:
            self.net = torch.hub.load("facebookresearch/dinov2", self.name).eval().requires_grad_(False)
        if next(self.net.parameters()).device != img.device:
            self.net = self.net.to(img.device)
        m = torch.tensor(IMG_MEAN, device=img.device).view(1, 3, 1, 1)
        s = torch.tensor(IMG_STD, device=img.device).view(1, 3, 1, 1)
        with torch.no_grad():
            return self.net.forward_features((img.float() / 255 - m) / s)["x_norm_patchtokens"]


class LoopBlock(nn.Module):
    """Pre-norm: 3D-RoPE self-attention over hand + object tokens, cross-attention to image tokens, MLP."""

    def __init__(self, dim, heads, rope):
        super().__init__()
        self.h, self.dh, self.rope = heads, dim // heads, rope
        self.n1, self.n2, self.n3, self.ni = (nn.LayerNorm(dim) for _ in range(4))
        self.qkv, self.o1 = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.q2, self.kv2, self.o2 = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def heads(self, x):
        return x.unflatten(-1, (self.h, self.dh)).transpose(1, 2)

    def forward(self, x, ang, img):
        q, k, v = (self.heads(t) for t in self.qkv(self.n1(x)).chunk(3, -1))
        q, k = self.rope.apply(q, ang), self.rope.apply(k, ang)
        x = x + self.o1(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2))
        q = self.heads(self.q2(self.n2(x)))
        k, v = (self.heads(t) for t in self.kv2(self.ni(img)).chunk(2, -1))
        x = x + self.o2(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2))
        return x + self.mlp(self.n3(x))


class RhoHeadV3(RhoHeadV2):
    """v2's encoder (stems, per-part and global self-attention, coarse rho_0) + a looped refinement block that also
    reads the two crop images."""

    def __init__(self, dim=256, heads=8, depth_self=2, depth_joint=2, n_freq=6, img_dim=384, step=0.1):
        super().__init__(dim=dim, heads=heads, depth_self=depth_self, depth_joint=depth_joint, depth_cross=0, K=1,
                         half=0.0, n_freq=n_freq)
        del self.cross, self.score, self.sig_scale
        self.step = step
        self.dino = FrozenDino()
        self.img_proj = nn.Linear(img_dim + 1 + 3 * (2 * n_freq + 1), dim)
        self.crop = nn.Parameter(torch.zeros(2, dim))
        self.loop_block = LoopBlock(dim, heads, self.rope)
        self.inj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.pool_q = nn.Parameter(torch.zeros(1, 1, dim))
        self.pool = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.read = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        for t in (self.crop, self.pool_q):
            nn.init.trunc_normal_(t, std=0.02)
        for m in (self.inj[-1], self.read[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def image_tokens(self, img, mfrac, fov, R, R_h, i):
        f = self.dino(img)  # (B, g*g, 384)
        g = int(round(f.shape[1] ** 0.5))
        rays = patch_rays(fov.float(), R.float(), R_h.float(), g)
        x = torch.cat([f.float(), mfrac.flatten(1)[..., None].float() / 255, fourier(rays, self.n_freq)], -1)
        return self.img_proj(x) + self.crop[i]

    def forward(self, z_h, z_o, R_h, L_h, R_o, L_o, img_h, img_o, m_h, m_o, fov_h, fov_o, init=None, loops=6,
                return_all=False):
        B = z_h.shape[0]
        toks, pos = [], []
        for i, (z, R, L) in enumerate(((z_h, R_h, L_h), (z_o, R_o, L_o))):
            geo = geometry(R.float(), L.float(), R_h.float()).to(z.dtype)
            t = self.stems[i](torch.cat([z, geo], 1))
            gp = F.avg_pool3d(geo.float(), 2).flatten(2).transpose(1, 2)
            t = t + self.geo_proj(fourier(gp, self.n_freq)).to(t.dtype) + self.part[i].to(t.dtype)
            toks.append(self.self_tf(t))
            pos.append(token_positions(R.float(), L.float(), R_h.float()))
        n = toks[0].shape[1]
        x = self.joint_tf(torch.cat([self.cls.expand(B, -1, -1).to(toks[0].dtype)] + toks, 1))
        y0 = self.out(self.norm(x[:, 0])).float()
        mu0, ls0 = y0[:, 0], y0[:, 1].clamp(-7.0, 1.0)
        x_enc = x[:, 1:]
        img = torch.cat([self.image_tokens(img_h, m_h, fov_h, R_h, R_h, 0),
                         self.image_tokens(img_o, m_o, fov_o, R_o, R_h, 1)], 1).to(x_enc.dtype)
        lr = (mu0.detach() if init is None else init).float()
        h, mus, lss = x_enc, [], []
        for _ in range(loops):
            h = h + self.inj(x_enc)
            ang = self.rope.angles(torch.cat([pos[0], pos[1] * lr.exp()[:, None, None]], 1))
            if self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(self.loop_block, h, ang, img, use_reentrant=False)
            else:
                h = self.loop_block(h, ang, img)
            p, _ = self.pool(self.pool_q.expand(B, -1, -1).to(h.dtype), h, h, need_weights=False)
            d = self.read(p[:, 0]).float()
            lr = lr.detach() + self.step * torch.tanh(d[:, 0])
            mus.append(lr)
            lss.append(d[:, 1].clamp(-7.0, 1.0))
        if return_all:
            return {"mu": mus[-1], "ls": lss[-1], "mu0": mu0, "ls0": ls0, "mus": mus, "lss": lss}
        return mus[-1], lss[-1]


# ---------------------------------------------------------------------------------------------------------------
# v3b: v2's sweep inside every loop (RAFT-style: score candidates around the current estimate, then update a state).
# Loop 0 is exactly v2 (31 candidates over +-15% around rho_0), so v3b warm-starts from a v2 checkpoint. Each later
# loop sweeps K_loc candidates in a window that halves every loop, centred on the previous answer. Between loops the
# hand tokens move toward the probability-weighted post-cross-attention tokens (a learned gate, 0 at init) and then
# read the two crop images (frozen DINOv2; zero-initialised block), so the next sweep scores with updated features.
# ---------------------------------------------------------------------------------------------------------------

class ImgCross(nn.Module):
    """Hand tokens read image tokens: pre-norm cross-attention + MLP, output projections zero-initialised."""

    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.nq, self.nk, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv, self.o = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        for m in (self.o, self.mlp[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def heads(self, x):
        return x.unflatten(-1, (self.h, self.dh)).transpose(1, 2)

    def forward(self, x, img):
        q = self.heads(self.q(self.nq(x)))
        k, v = (self.heads(t) for t in self.kv(self.nk(img)).chunk(2, -1))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2))
        return x + self.mlp(self.n2(x))


class RhoHeadV3b(RhoHeadV2):
    def __init__(self, dim=256, heads=8, depth_self=2, depth_joint=2, depth_cross=2, K=31, half=0.15, n_freq=6,
                 K_loc=15, half_loc=0.04, img_dim=384):
        super().__init__(dim=dim, heads=heads, depth_self=depth_self, depth_joint=depth_joint, depth_cross=depth_cross,
                         K=K, half=half, n_freq=n_freq)
        self.K_loc, self.half_loc = K_loc, half_loc
        self.dino = FrozenDino()
        self.img_proj = nn.Linear(img_dim + 1 + 3 * (2 * n_freq + 1), dim)
        self.crop = nn.Parameter(torch.zeros(2, dim))
        nn.init.trunc_normal_(self.crop, std=0.02)
        self.img_blk = ImgCross(dim, heads)
        self.gate = nn.Parameter(torch.zeros(()))  # state update toward the expected post-cross tokens

    image_tokens = RhoHeadV3.image_tokens

    def window(self, t):
        return (self.K, self.half) if t == 0 else (self.K_loc, max(self.half_loc * 0.5 ** (t - 1), 0.005))

    def sweep(self, xh, xo, ang_h, pos_o, lr):
        ang_o = self.rope.angles(pos_o[:, None] * lr.exp()[..., None, None])
        for blk in self.cross:
            if self.training and torch.is_grad_enabled():
                xh = torch.utils.checkpoint.checkpoint(blk, xh, xo, ang_h, ang_o, use_reentrant=False)
            else:
                xh = blk(xh, xo, ang_h, ang_o)
        return self.score(xh.mean(-2)).squeeze(-1).float(), xh  # (B, K), (B, K, Nh, D)

    def forward(self, z_h, z_o, R_h, L_h, R_o, L_o, img_h, img_o, m_h, m_o, fov_h, fov_o, init=None, loops=4,
                return_all=False):
        B = z_h.shape[0]
        toks, pos = [], []
        for i, (z, R, L) in enumerate(((z_h, R_h, L_h), (z_o, R_o, L_o))):
            geo = geometry(R.float(), L.float(), R_h.float()).to(z.dtype)
            t = self.stems[i](torch.cat([z, geo], 1))
            gp = F.avg_pool3d(geo.float(), 2).flatten(2).transpose(1, 2)
            t = t + self.geo_proj(fourier(gp, self.n_freq)).to(t.dtype) + self.part[i].to(t.dtype)
            toks.append(self.self_tf(t))
            pos.append(token_positions(R.float(), L.float(), R_h.float()))
        n = toks[0].shape[1]
        x = self.joint_tf(torch.cat([self.cls.expand(B, -1, -1).to(toks[0].dtype)] + toks, 1))
        y0 = self.out(self.norm(x[:, 0])).float()
        mu0, ls0 = y0[:, 0], y0[:, 1].clamp(-7.0, 1.0)
        xh, xo = x[:, 1:1 + n], x[:, 1 + n:]
        img = None
        if loops > 1:
            img = torch.cat([self.image_tokens(img_h, m_h, fov_h, R_h, R_h, 0),
                             self.image_tokens(img_o, m_o, fov_o, R_o, R_h, 1)], 1).to(xh.dtype)
        ang_h = self.rope.angles(pos[0])
        c = (mu0.detach() if init is None else init).float()
        outs = []
        for t in range(loops):
            K, h = self.window(t)
            lr = c[:, None] + torch.linspace(-h, h, K, device=c.device)[None]
            logits, xk = self.sweep(xh, xo, ang_h, pos[1], lr)
            p = logits.softmax(-1)
            mu = (p * lr).sum(-1)
            var = (p * (lr - mu[:, None]) ** 2).sum(-1)
            ls = (0.5 * (var + 1e-6).log() + self.sig_scale).clamp(-7.0, 1.0)
            outs.append({"logits": logits, "lr": lr, "mu": mu, "ls": ls})
            if t < loops - 1:
                xe = (p[..., None, None].to(xk.dtype) * xk).sum(1)  # expected hand tokens after the cross blocks
                xh = xh + self.gate.to(xh.dtype) * (xe - xh)
                xh = self.img_blk(xh, img)
                c = mu.detach()
        if return_all:
            return {"mu": outs[-1]["mu"], "ls": outs[-1]["ls"], "mu0": mu0, "ls0": ls0, "loops": outs,
                    "mus": [o["mu"] for o in outs]}
        return outs[-1]["mu"], outs[-1]["ls"]


# ---------------------------------------------------------------------------------------------------------------
# v4: v2 + a fine contact stage at the latent's native 16^3 resolution. v2's coarse sweep (8^3 tokens, +-15%) gives a
# first answer; then each part is re-tokenised at 16^3 (no stride; each fine token also gets its coarse token's
# context), and only the tokens in the contact zone are kept: hand tokens nearest the object and object tokens nearest
# the hand at the current rho, ranked by distance minus a learned saliency (empty space vs surface). A fine sweep (33
# candidates over +-4%) scores them with 3D-RoPE hand -> object cross-attention. Looped (loops > 2): each later fine
# loop re-centres on the previous answer, halves the window, re-selects the contact tokens, and moves the selected
# hand tokens toward the probability-weighted post-cross tokens (gate, 0 at init). Output format matches v3b: loop 0
# is the coarse (v2) sweep, loops 1.. the fine ones.
# ---------------------------------------------------------------------------------------------------------------

class FineStem(nn.Module):
    def __init__(self, dim):
        super().__init__()
        c = LAT_CH + GEO_CH
        self.net = nn.Sequential(
            nn.Conv3d(c, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv3d(64, dim, 3, padding=1))

    def forward(self, x):
        return self.net(x).flatten(2).transpose(1, 2)  # (B, 16^3, dim)


def upsample_tokens(x, res=RES // 2):
    """(B, res^3, D) coarse tokens -> (B, (2 res)^3, D) by nearest upsampling on the grid."""
    B, _, D = x.shape
    g = x.transpose(1, 2).reshape(B, D, res, res, res)
    return F.interpolate(g, scale_factor=2, mode="nearest").flatten(2).transpose(1, 2)


def gather_tokens(x, idx):
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))


class RhoHeadV4(RhoHeadV2):
    def __init__(self, dim=256, heads=8, depth_self=2, depth_joint=2, depth_cross=2, K=31, half=0.15, n_freq=6,
                 K_fine=33, half_fine=0.04, n_sel=384, depth_fine=2):
        super().__init__(dim=dim, heads=heads, depth_self=depth_self, depth_joint=depth_joint, depth_cross=depth_cross,
                         K=K, half=half, n_freq=n_freq)
        self.K_fine, self.half_fine, self.n_sel = K_fine, half_fine, n_sel
        self.fine_stems = nn.ModuleList([FineStem(dim), FineStem(dim)])
        self.fine_ctx = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.fine_geo = nn.Linear(GEO_CH * (2 * n_freq + 1), dim)
        self.fine_part = nn.Parameter(torch.zeros(2, dim))
        nn.init.trunc_normal_(self.fine_part, std=0.02)
        self.sal = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        nn.init.zeros_(self.sal[-1].weight)
        nn.init.zeros_(self.sal[-1].bias)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.fine_self = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.fine_cross = nn.ModuleList([SweepCross(dim, heads, self.rope) for _ in range(depth_fine)])
        self.fine_score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.fine_score[-1].weight)
        nn.init.zeros_(self.fine_score[-1].bias)
        self.fine_sig = nn.Parameter(torch.zeros(()))
        self.gate = nn.Parameter(torch.zeros(()))

    def window(self, t):
        return (self.K, self.half) if t == 0 else (self.K_fine, max(self.half_fine * 0.5 ** (t - 1), 0.005))

    def run_cross(self, blocks, xh, xo, ang_h, pos_o, lr, score):
        ang_o = self.rope.angles(pos_o[:, None] * lr.exp()[..., None, None])
        for blk in blocks:
            if self.training and torch.is_grad_enabled():
                xh = torch.utils.checkpoint.checkpoint(blk, xh, xo, ang_h, ang_o, use_reentrant=False)
            else:
                xh = blk(xh, xo, ang_h, ang_o)
        return score(xh.mean(-2)).squeeze(-1).float(), xh

    def select(self, fh, fo, sh, so, ph, po, pch, pco, c, cell):
        """Contact-zone tokens at log rho c: hand fine tokens nearest the coarse object tokens (at rho) and object fine
        tokens (at rho) nearest the coarse hand tokens; rank = saliency - distance / cell."""
        rho = c.exp()[:, None, None]
        dh = torch.cdist(ph, pco * rho).amin(-1)  # (B, Nf)
        do = torch.cdist(po * rho, pch).amin(-1)
        k = min(self.n_sel, fh.shape[1])
        ih = (sh.detach() - dh / cell).topk(k, -1).indices
        io = (so.detach() - do / cell).topk(k, -1).indices
        return ih, io

    def forward(self, z_h, z_o, R_h, L_h, R_o, L_o, img_h=None, img_o=None, m_h=None, m_o=None, fov_h=None,
                fov_o=None, init=None, loops=2, return_all=False):
        B = z_h.shape[0]
        toks, pos, geos = [], [], []
        for i, (z, R, L) in enumerate(((z_h, R_h, L_h), (z_o, R_o, L_o))):
            geo = geometry(R.float(), L.float(), R_h.float()).to(z.dtype)
            geos.append(geo)
            t = self.stems[i](torch.cat([z, geo], 1))
            gp = F.avg_pool3d(geo.float(), 2).flatten(2).transpose(1, 2)
            t = t + self.geo_proj(fourier(gp, self.n_freq)).to(t.dtype) + self.part[i].to(t.dtype)
            toks.append(self.self_tf(t))
            pos.append(token_positions(R.float(), L.float(), R_h.float()))
        n = toks[0].shape[1]
        x = self.joint_tf(torch.cat([self.cls.expand(B, -1, -1).to(toks[0].dtype)] + toks, 1))
        y0 = self.out(self.norm(x[:, 0])).float()
        mu0, ls0 = y0[:, 0], y0[:, 1].clamp(-7.0, 1.0)
        xh, xo = x[:, 1:1 + n], x[:, 1 + n:]
        c = (mu0.detach() if init is None else init).float()
        outs = []
        # loop 0: v2's coarse sweep
        lr = c[:, None] + self.offsets(z_h.device)[None]
        logits, _ = self.run_cross(self.cross, xh, xo, self.rope.angles(pos[0]), pos[1], lr, self.score)
        p = logits.softmax(-1)
        mu = (p * lr).sum(-1)
        ls = (0.5 * ((p * (lr - mu[:, None]) ** 2).sum(-1) + 1e-6).log() + self.sig_scale).clamp(-7.0, 1.0)
        outs.append({"logits": logits, "lr": lr, "mu": mu, "ls": ls})
        if loops > 1:
            fine, fpos, sal = [], [], []
            for i, (z, R, L, xc) in enumerate(((z_h, R_h, L_h, xh), (z_o, R_o, L_o, xo))):
                geo = geos[i]
                f = self.fine_stems[i](torch.cat([z, geo], 1))
                gf = geo.float().flatten(2).transpose(1, 2)
                f = (f + self.fine_geo(fourier(gf, self.n_freq)).to(f.dtype) + self.fine_ctx(upsample_tokens(xc))
                     + self.fine_part[i].to(f.dtype))
                fine.append(f)
                sal.append(self.sal(f).squeeze(-1).float())
                fpos.append(token_positions(R.float(), L.float(), R_h.float(), res=RES))
            cell = (fpos[0][:, 1] - fpos[0][:, 0]).norm(dim=-1)[:, None]  # fine cell size at unit depth
            fh_state = fine[0]
            for t in range(1, loops):
                c = mu.detach()
                ih, io = self.select(fh_state, fine[1], sal[0], sal[1], fpos[0], fpos[1], pos[0], pos[1], c, cell)
                gh = 2 * torch.sigmoid(gather_tokens(sal[0][..., None], ih)).to(fh_state.dtype)
                go = 2 * torch.sigmoid(gather_tokens(sal[1][..., None], io)).to(fh_state.dtype)
                xs_h = self.fine_self(gather_tokens(fh_state, ih) * gh)
                xs_o = self.fine_self(gather_tokens(fine[1], io) * go)
                ph, po = gather_tokens(fpos[0], ih), gather_tokens(fpos[1], io)
                K, h = self.window(t)
                lr = c[:, None] + torch.linspace(-h, h, K, device=c.device)[None]
                logits, xk = self.run_cross(self.fine_cross, xs_h, xs_o, self.rope.angles(ph), po, lr,
                                            self.fine_score)
                p = logits.softmax(-1)
                mu = (p * lr).sum(-1)
                ls = (0.5 * ((p * (lr - mu[:, None]) ** 2).sum(-1) + 1e-6).log() + self.fine_sig).clamp(-7.0, 1.0)
                outs.append({"logits": logits, "lr": lr, "mu": mu, "ls": ls})
                if t < loops - 1:
                    xe = (p[..., None, None].to(xk.dtype) * xk).sum(1)  # (B, n_sel, D)
                    d = self.gate.to(xe.dtype) * (xe - xs_h)
                    fh_state = fh_state + torch.zeros_like(fh_state).scatter(
                        1, ih[..., None].expand(-1, -1, d.shape[-1]), d.to(fh_state.dtype))
        if return_all:
            return {"mu": outs[-1]["mu"], "ls": outs[-1]["ls"], "mu0": mu0, "ls0": ls0, "loops": outs,
                    "mus": [o["mu"] for o in outs]}
        return outs[-1]["mu"], outs[-1]["ls"]


# ---------------------------------------------------------------------------------------------------------------
# v5: v2 + a fine stage on the decoded surfaces. Each part's latent is decoded once (frozen ss decoder, 64^3
# occupancy; rho-free, since a part is decoded in its own crop cube) to surface points with normals. Loop 0 is v2's
# coarse sweep. Each fine loop: at the current rho, keep the n_sel hand surface points nearest the object's surface
# and the n_sel object points nearest the hand's (true contact patches, ~3.5 mm cells), embed each from its latent
# feature (trilinear), normal, cell geometry and its coarse v2 token; one self-attention layer per part; then a fine
# sweep (33 candidates over +-4%, halved each later loop) of 3D-RoPE hand -> object cross-attention, scored as v2.
# Looped: re-centre, re-select the contact points at the new rho (ICP-like), and move the hand point features toward
# the probability-weighted post-cross features (gate, 0 at init). Output format as v3b / v4.
# ---------------------------------------------------------------------------------------------------------------

def point_positions(idx, R, L, R_ref, res=64):
    """idx (B, n, 3) cell indices of a res^3 grid -> unit-depth positions in the reference crop frame (B, n, 3) and the
    grid coordinates g in [-0.5, 0.5]."""
    B = R.shape[0]
    g = (idx.float() + 0.5) / res - 0.5
    p = grid_to_cam(g, R, torch.ones(B, device=R.device, dtype=R.dtype), L)
    return torch.einsum("bij,bnj->bni", R_ref, p), g


class RhoHeadV5(RhoHeadV2):
    def __init__(self, dim=256, heads=8, depth_self=2, depth_joint=2, depth_cross=2, K=31, half=0.15, n_freq=6,
                 K_fine=33, half_fine=0.04, n_sel=256, depth_fine=2, n_sub=1024, img_dim=0):
        super().__init__(dim=dim, heads=heads, depth_self=depth_self, depth_joint=depth_joint, depth_cross=depth_cross,
                         K=K, half=half, n_freq=n_freq)
        self.K_fine, self.half_fine, self.n_sel, self.n_sub = K_fine, half_fine, n_sel, n_sub
        if img_dim:  # pixel-aligned stage 1 image features (its DINOv3 patch map at 512 px), zero-initialised
            self.img_in = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, dim), nn.GELU(),
                                        nn.Linear(dim, dim))
            nn.init.zeros_(self.img_in[-1].weight)
            nn.init.zeros_(self.img_in[-1].bias)
        self.pts_in = nn.Sequential(nn.Linear(LAT_CH + 3 + GEO_CH * (2 * n_freq + 1), dim), nn.GELU(),
                                    nn.Linear(dim, dim))
        self.fine_ctx = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.fine_part = nn.Parameter(torch.zeros(2, dim))
        nn.init.trunc_normal_(self.fine_part, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.fine_self = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.fine_rope = Rope3D(heads, dim // heads, lam_min=0.002, lam_max=0.5)
        self.fine_cross = nn.ModuleList([SweepCross(dim, heads, self.fine_rope) for _ in range(depth_fine)])
        self.fine_score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.fine_score[-1].weight)
        nn.init.zeros_(self.fine_score[-1].bias)
        self.fine_sig = nn.Parameter(torch.zeros(()))
        self.gate = nn.Parameter(torch.zeros(()))

    window = RhoHeadV4.window

    def run_cross(self, blocks, rope, xh, xo, pos_h, pos_o, lr, score):
        ang_h = rope.angles(pos_h)
        ang_o = rope.angles(pos_o[:, None] * lr.exp()[..., None, None])
        for blk in blocks:
            if self.training and torch.is_grad_enabled():
                xh = torch.utils.checkpoint.checkpoint(blk, xh, xo, ang_h, ang_o, use_reentrant=False)
            else:
                xh = blk(xh, xo, ang_h, ang_o)
        return score(xh.mean(-2)).squeeze(-1).float(), xh

    def point_feats(self, z, idx, nrm, R, L, R_h, xc, i, img=None):
        """Per surface point: latent (trilinear), normal and cell geometry in the hand frame, + its coarse token, + (with
        img = (feature map,) of the part's crop) the image features at the pixel the point projects to (the
        crop camera looks down the cube's axis: x_n = 2 g_x / (1 - g_z L), y_n = -2 g_y / (1 - g_z L); rho-free)."""
        pos, g = point_positions(idx, R.float(), L.float(), R_h.float())
        grid = (g.flip(-1) * 2)[:, :, None, None]  # (B, n, 1, 1, 3): grid_sample's (x, y, z) = (k, j, i)
        lat = F.grid_sample(z.float(), grid, align_corners=False).squeeze(-1).squeeze(-1).transpose(1, 2)
        n = nrm.float() / 127
        n_cam = torch.einsum("bnc,bcd->bnd", torch.stack([n[..., 0], -n[..., 1], -n[..., 2]], -1), R.float())
        n_ref = torch.einsum("bij,bnj->bni", R_h.float(), n_cam)
        nr = pos.norm(dim=-1, keepdim=True)
        geo = torch.cat([pos / nr, nr.log()], -1)
        f = self.pts_in(torch.cat([lat, n_ref, fourier(geo, self.n_freq)], -1).to(xc.dtype))
        c = (idx.long() // 8)
        ci = c[..., 0] * 64 + c[..., 1] * 8 + c[..., 2]
        f = f + self.fine_ctx(torch.gather(xc, 1, ci[..., None].expand(-1, -1, xc.shape[-1]))) + self.fine_part[i]
        if img is not None and hasattr(self, "img_in"):
            den = 1 - g[..., 2] * L.float().view(-1, 1)
            uv = torch.stack([2 * g[..., 0] / den, -2 * g[..., 1] / den], -1)[:, :, None]  # (B, n, 1, 2)
            fi = torch.cat([F.grid_sample(m.float(), uv, mode="bilinear", align_corners=False)[..., 0]
                            for m in img], 1).transpose(1, 2)  # (B, n, C)
            f = f + self.img_in(fi.to(f.dtype))
        return f, pos

    @torch.no_grad()
    def select(self, ph, vh, po, vo, c):
        rho = c.exp()[:, None, None]
        B = ph.shape[0]

        def sub(p, v):
            s = torch.rand(v.shape, device=v.device).masked_fill(~v, -1.0).topk(min(self.n_sub, v.shape[1]), -1)
            return torch.gather(p, 1, s.indices[..., None].expand(-1, -1, 3)), torch.gather(v, 1, s.indices)

        oh, ovh = sub(ph, vh)
        oo, ovo = sub(po * rho, vo)
        dh = torch.cdist(ph, oo).masked_fill(~ovo[:, None], 1e3).amin(-1).masked_fill(~vh, 1e4)
        do = torch.cdist(po * rho, oh).masked_fill(~ovh[:, None], 1e3).amin(-1).masked_fill(~vo, 1e4)
        k = min(self.n_sel, ph.shape[1])
        return (-dh).topk(k, -1).indices, (-do).topk(k, -1).indices

    def forward(self, z_h, z_o, R_h, L_h, R_o, L_o, pts=None, init=None, loops=2, return_all=False, img=None, **_):
        B = z_h.shape[0]
        toks, pos = [], []
        for i, (z, R, L) in enumerate(((z_h, R_h, L_h), (z_o, R_o, L_o))):
            geo = geometry(R.float(), L.float(), R_h.float()).to(z.dtype)
            t = self.stems[i](torch.cat([z, geo], 1))
            gp = F.avg_pool3d(geo.float(), 2).flatten(2).transpose(1, 2)
            t = t + self.geo_proj(fourier(gp, self.n_freq)).to(t.dtype) + self.part[i].to(t.dtype)
            toks.append(self.self_tf(t))
            pos.append(token_positions(R.float(), L.float(), R_h.float()))
        n = toks[0].shape[1]
        x = self.joint_tf(torch.cat([self.cls.expand(B, -1, -1).to(toks[0].dtype)] + toks, 1))
        y0 = self.out(self.norm(x[:, 0])).float()
        mu0, ls0 = y0[:, 0], y0[:, 1].clamp(-7.0, 1.0)
        xh, xo = x[:, 1:1 + n], x[:, 1 + n:]
        c = (mu0.detach() if init is None else init).float()
        lr = c[:, None] + self.offsets(z_h.device)[None]
        logits, _ = self.run_cross(self.cross, self.rope, xh, xo, pos[0], pos[1], lr, self.score)
        p = logits.softmax(-1)
        mu = (p * lr).sum(-1)
        ls = (0.5 * ((p * (lr - mu[:, None]) ** 2).sum(-1) + 1e-6).log() + self.sig_scale).clamp(-7.0, 1.0)
        outs = [{"logits": logits, "lr": lr, "mu": mu, "ls": ls}]
        if loops > 1:
            ih_, nh_, vh, io_, no_, vo = pts
            fh, ph = self.point_feats(z_h, ih_, nh_, R_h, L_h, R_h, xh, 0, None if img is None else img[:1])
            fo, po = self.point_feats(z_o, io_, no_, R_o, L_o, R_h, xo, 1, None if img is None else img[1:])
            for t in range(1, loops):
                c = mu.detach()
                sh, so = self.select(ph, vh, po, vo, c)
                xs_h = self.fine_self(gather_tokens(fh, sh))
                xs_o = self.fine_self(gather_tokens(fo, so))
                K, h = self.window(t)
                lr = c[:, None] + torch.linspace(-h, h, K, device=c.device)[None]
                logits, xk = self.run_cross(self.fine_cross, self.fine_rope, xs_h, xs_o, gather_tokens(ph, sh),
                                            gather_tokens(po, so), lr, self.fine_score)
                p = logits.softmax(-1)
                mu = (p * lr).sum(-1)
                ls = (0.5 * ((p * (lr - mu[:, None]) ** 2).sum(-1) + 1e-6).log() + self.fine_sig).clamp(-7.0, 1.0)
                outs.append({"logits": logits, "lr": lr, "mu": mu, "ls": ls})
                if t < loops - 1:
                    xe = (p[..., None, None].to(xk.dtype) * xk).sum(1)
                    d = self.gate.to(xe.dtype) * (xe - xs_h)
                    fh = fh + torch.zeros_like(fh).scatter(1, sh[..., None].expand(-1, -1, d.shape[-1]),
                                                           d.to(fh.dtype))
        if return_all:
            return {"mu": outs[-1]["mu"], "ls": outs[-1]["ls"], "mu0": mu0, "ls0": ls0, "loops": outs,
                    "mus": [o["mu"] for o in outs]}
        return outs[-1]["mu"], outs[-1]["ls"]


# ---------------------------------------------------------------------------------------------------------------
# v6: gap head. v2's backbone and sweep, plus a per-point gap prediction on the decoded surface points: for each hand
# surface point its distance to the object's surface, and for each object point its distance to the hand's, as a mean
# and an uncertainty. The points see only content (latent, normal, ray direction, their coarse token) and each other
# (joint attention over both parts, no relative 3D position), so the gaps are inferred, not read off a placement.
# Registration as likelihood: at every sweep candidate rho_k the actual gaps of the decoded shapes placed at rho_k are
# computed (no gradient) and scored under the predicted gaps; the tempered log-likelihood is added to the sweep logits
# and the posterior over candidates gives (mu, sigma) as before. Contact per point = P(gap < thr) under that posterior
# (geometric), or from the predicted gap alone. Units: gap x 100 / hand depth (1.0 ~ 6 mm at 0.6 m), clipped at cap.
# ---------------------------------------------------------------------------------------------------------------

class RhoHeadV6(RhoHeadV2):
    def __init__(self, dim=256, heads=8, depth_self=2, depth_joint=2, depth_cross=2, K=31, half=0.15, n_freq=6,
                 n_pt=384, n_ref=2048, depth_gap=2, cap=4.0, scale=100.0, thr=1.0):
        super().__init__(dim=dim, heads=heads, depth_self=depth_self, depth_joint=depth_joint, depth_cross=depth_cross,
                         K=K, half=half, n_freq=n_freq)
        self.n_pt, self.n_ref, self.cap, self.scale, self.thr = n_pt, n_ref, cap, scale, thr
        # same names and shapes as v5's point machinery, so a v5 checkpoint warm-starts them
        self.pts_in = nn.Sequential(nn.Linear(LAT_CH + 3 + GEO_CH * (2 * n_freq + 1), dim), nn.GELU(),
                                    nn.Linear(dim, dim))
        self.fine_ctx = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.fine_part = nn.Parameter(torch.zeros(2, dim))
        nn.init.trunc_normal_(self.fine_part, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.gap_tf = nn.TransformerEncoder(layer, depth_gap, enable_nested_tensor=False)
        self.gap_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        nn.init.zeros_(self.gap_out[-1].weight)
        nn.init.zeros_(self.gap_out[-1].bias)
        self.lik_w = nn.Parameter(torch.tensor(0.0))  # temperature of the gap likelihood
        self.gap_sig = nn.Parameter(torch.zeros(()))

    point_feats = RhoHeadV5.point_feats

    @torch.no_grad()
    def gaps(self, ph, vh, po, vo, lr, rh, rvh, ro, rvo, chunk=4):
        """Actual gaps at candidates lr (B, K): hand points ph (B, n, 3) to the object reference surface ro * rho, and
        object points po * rho to the hand reference rh; in units of scale / hand depth, clipped at cap. -> (B, K, 2n)."""
        out = []
        for s in range(0, lr.shape[1], chunk):
            r = lr[:, s:s + chunk].exp()[..., None, None]  # (B, k, 1, 1)
            dh = torch.cdist(ph[:, None].expand(-1, r.shape[1], -1, -1).contiguous(), ro[:, None] * r)
            dh = dh.masked_fill(~rvo[:, None, None], 1e3).amin(-1)
            do = torch.cdist(po[:, None] * r, rh[:, None].expand(-1, r.shape[1], -1, -1).contiguous())
            do = do.masked_fill(~rvh[:, None, None], 1e3).amin(-1)
            out.append(torch.cat([dh, do], -1))
        return (torch.cat(out, 1) * self.scale).clamp(max=self.cap)

    def forward(self, z_h, z_o, R_h, L_h, R_o, L_o, pts=None, init=None, y=None, return_all=False, img=None, **_):
        B = z_h.shape[0]
        toks, pos = [], []
        for i, (z, R, L) in enumerate(((z_h, R_h, L_h), (z_o, R_o, L_o))):
            geo = geometry(R.float(), L.float(), R_h.float()).to(z.dtype)
            t = self.stems[i](torch.cat([z, geo], 1))
            gp = F.avg_pool3d(geo.float(), 2).flatten(2).transpose(1, 2)
            t = t + self.geo_proj(fourier(gp, self.n_freq)).to(t.dtype) + self.part[i].to(t.dtype)
            toks.append(self.self_tf(t))
            pos.append(token_positions(R.float(), L.float(), R_h.float()))
        n = toks[0].shape[1]
        x = self.joint_tf(torch.cat([self.cls.expand(B, -1, -1).to(toks[0].dtype)] + toks, 1))
        y0 = self.out(self.norm(x[:, 0])).float()
        mu0, ls0 = y0[:, 0], y0[:, 1].clamp(-7.0, 1.0)
        xh, xo = x[:, 1:1 + n], x[:, 1 + n:]
        c = (mu0.detach() if init is None else init).float()
        lr = c[:, None] + self.offsets(z_h.device)[None]
        ang_h = self.rope.angles(pos[0])
        ang_o = self.rope.angles(pos[1][:, None] * lr.exp()[..., None, None])
        xc = xh
        for blk in self.cross:
            if self.training and torch.is_grad_enabled():
                xc = torch.utils.checkpoint.checkpoint(blk, xc, xo, ang_h, ang_o, use_reentrant=False)
            else:
                xc = blk(xc, xo, ang_h, ang_o)
        logits = self.score(xc.mean(-2)).squeeze(-1).float()
        p = logits.softmax(-1)
        mu_s = (p * lr).sum(-1)
        ls_s = (0.5 * ((p * (lr - mu_s[:, None]) ** 2).sum(-1) + 1e-6).log() + self.sig_scale).clamp(-7.0, 1.0)
        # gap head on the decoded surface points (they are stored valid-first in random order: a prefix is a sample)
        ih, nh, vh, io, no, vo = pts
        m = self.n_pt
        fh, ph = self.point_feats(z_h, ih[:, :m], nh[:, :m], R_h, L_h, R_h, xh, 0)
        fo, po = self.point_feats(z_o, io[:, :m], no[:, :m], R_o, L_o, R_h, xo, 1)
        with torch.no_grad():
            rh, _ = point_positions(ih[:, :self.n_ref], R_h.float(), L_h.float(), R_h.float())
            ro, _ = point_positions(io[:, :self.n_ref], R_o.float(), L_o.float(), R_h.float())
        val = torch.cat([vh[:, :m], vo[:, :m]], 1)
        g = self.gap_tf(torch.cat([fh, fo], 1), src_key_padding_mask=~val)
        go = self.gap_out(g).float()
        gm = self.cap * torch.sigmoid(go[..., 0] - 1.0)  # predicted gap (init ~ 0.27 cap)
        gs = (go[..., 1] + 0.7).clamp(-4.0, 2.0).exp()  # its sd (init 2.0: untrained gaps barely move the sweep)
        d = self.gaps(ph, vh[:, :m], po, vo[:, :m], lr, rh, vh[:, :self.n_ref], ro, vo[:, :self.n_ref])  # (B, K, 2m)
        w = val.float()[:, None]
        ll = -(0.5 * ((d - gm[:, None]) / gs[:, None]) ** 2 * w).sum(-1) / w.sum(-1).clamp(min=1)  # (B, K)
        lg = logits + self.lik_w.exp() * ll
        q = lg.softmax(-1)
        mu = (q * lr).sum(-1)
        ls = (0.5 * ((q * (lr - mu[:, None]) ** 2).sum(-1) + 1e-6).log() + self.gap_sig).clamp(-7.0, 1.0)
        if not return_all:
            return mu, ls
        o = {"mu": mu, "ls": ls, "mu0": mu0, "ls0": ls0, "logits": logits, "lr": lr, "mu_s": mu_s, "ls_s": ls_s,
             "lg": lg, "gm": gm, "gs": gs, "val": val,
             "contact": (q[..., None] * (d < self.thr).float()).sum(1),  # P(gap < thr) under the depth posterior
             "contact_pred": torch.distributions.Normal(gm, gs).cdf(torch.full_like(gm, self.thr))}
        if y is not None:
            o["lab"] = self.gaps(ph, vh[:, :m], po, vo[:, :m], y.float()[:, None], rh, vh[:, :self.n_ref], ro,
                                 vo[:, :self.n_ref])[:, 0]
        return o


def gap_nll(o):
    """Gaussian NLL of the true-rho gaps under the predicted (gm, gs), over valid points."""
    w = o["val"].float()
    t = 0.5 * ((o["lab"] - o["gm"]) / o["gs"]) ** 2 + o["gs"].log()
    return (t * w).sum() / w.sum().clamp(min=1)
