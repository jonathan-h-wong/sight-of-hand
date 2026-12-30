"""Depth-free image cross-attention between the hand and object paths of the paired stage 1 model.

The geometric exchange (exchange.py) reads the partner's residual stream at this sample's token positions mapped into
the partner cube, which needs both crop depths; with a learned object depth that mapping is only as good as the depth.
This module needs no depth: after each hooked block every token cross-attends to the partner crop's DINO tokens (the
partner's own image conditioning, cond["global"], already computed for the forward), with

    keys/values = W(LN(partner DINO token)) + PE(ray of that partner patch, in this sample's cube axes)
    queries     = W(LN(h)) + PE(this token's cell centre in its own cube)
    h <- h + U attn(q, k, v) * g,     U zero-initialized, so a fresh install is the model without it

A partner patch's ray (the camera ray through its crop pixel) is known without either depth: crop camera
d = ((u + 0.5) / n * 2 - 1, (v + 0.5) / n * 2 - 1, 1) * (L_n / 2, L_n / 2, 1) (tan(camera_angle_x / 2) = L_n / 2,
sight_of_hand.b0.crop), camera frame d R_partner (q = R p), this sample's crop frame R_own d, grid axes (x, -y, -z).
Non-patch tokens (CLS, registers: the first M - n^2) get a learned embedding instead of a ray. g is 1 unless the
partner's conditioning is all zero (CFG-dropped / unconditional rows) or the pair is switched off (set_imgx on).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sight_of_hand.pair.exchange import _fourier, _rep, cell_centres, partner_index

NPATCH = 32


@torch.no_grad()
def patch_rays(R, L, n=NPATCH):
    """R (B,3,3), L (B,) crop rotations / cube sides, pairs adjacent -> (B, n^2, 3): unit direction of each of the
    partner crop's patch rays, row-major (v slowest) as DINO's patch tokens, in this sample's grid axes."""
    B = R.shape[0]
    j = partner_index(B, R.device)
    ax = ((torch.arange(n, device=R.device, dtype=R.dtype) + 0.5) / n) * 2 - 1
    vv, uu = torch.meshgrid(ax, ax, indexing="ij")
    half = (L[j] / 2).view(B, 1)
    d = torch.stack([uu.reshape(1, -1) * half, vv.reshape(1, -1) * half, torch.ones(B, n * n, device=R.device,
                                                                                    dtype=R.dtype)], -1)
    cam = torch.einsum("bnc,bcd->bnd", d, R[j])  # crop -> camera: p = R^T q, row form q R
    own = torch.einsum("bdc,bnc->bnd", R, cam)   # camera -> this crop: q = R p
    g = torch.stack([own[..., 0], -own[..., 1], -own[..., 2]], -1)
    return F.normalize(g, dim=-1)


class ImgXBlock(nn.Module):
    def __init__(self, ch, ctx, d=256, heads=8, nf=6):
        super().__init__()
        self.heads, self.d = heads, d
        self.nq, self.q = nn.LayerNorm(ch), nn.Linear(ch, d)
        self.nk, self.kv = nn.LayerNorm(ctx), nn.Linear(ctx, 2 * d)
        self.qpe = nn.Linear(6 * nf, d)
        self.kpe = nn.Sequential(nn.Linear(6 * nf, d), nn.GELU(), nn.Linear(d, d))
        self.extra = nn.Parameter(torch.zeros(d))
        self.out = nn.Linear(d, ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.nf = nf

    def forward(self, h, ctx, rays, gate, pos):
        """h (B,N,C) tokens, ctx (B,M,Cc) each sample's own DINO tokens, rays (B,n^2,3) partner patch rays in this
        sample's grid axes, gate (B,), pos (N,3) token cell centres."""
        B, N, C = h.shape
        j = partner_index(B, h.device)
        c = ctx[j].float()
        M, P = c.shape[1], rays.shape[1]
        if M < P:
            raise RuntimeError(f"img xattn: {M} context tokens < {P} patches")
        kv = self.kv(self.nk(c))
        pe = torch.cat([self.extra.view(1, 1, -1).expand(B, M - P, -1),
                        self.kpe(_fourier(rays.float(), self.nf))], 1)
        k, v = (kv[..., :self.d] + pe), kv[..., self.d:]
        q = self.q(self.nq(h.float())) + self.qpe(_fourier(pos.float(), self.nf))[None]
        sh = lambda x: x.view(B, -1, self.heads, self.d // self.heads).transpose(1, 2)
        o = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(1, 2).reshape(B, N, self.d)
        return h + (self.out(o) * gate.float().view(B, 1, 1)).to(h.dtype)


class _ICtx:
    def __init__(self):
        self.rays = self.on = None


def install(model, every=4, first=None, d=256, heads=8, ctx=1024):
    """Add model.pair_imgx (ModuleDict keyed by block index; blocks every-1, 2*every-1, ...) and forward hooks that
    read each block's cond argument (global DINO tokens). Returns the block indices."""
    if hasattr(model, "pair_imgx"):
        return [int(k) for k in model.pair_imgx]
    ch = model.model_channels
    first = every - 1 if first is None else first
    idx = list(range(first, len(model.blocks), every))
    dev = next(model.parameters()).device
    model.pair_imgx = nn.ModuleDict({str(k): ImgXBlock(ch, ctx, d, heads).to(dev) for k in idx})
    model._imgx_ctx = _ICtx()
    model._imgx_pos = None

    def hook_for(k):
        def hook(module, args, out):
            c = model._imgx_ctx
            if c.rays is None:
                return out
            cond = args[2]
            g_tok = cond["global"] if isinstance(cond, dict) else cond[0]
            B = out.shape[0]
            if model._imgx_pos is None or model._imgx_pos.device != out.device:
                model._imgx_pos = cell_centres(device=out.device)
            j = partner_index(B, out.device)
            gate = (g_tok[j].float().abs().flatten(1).amax(1) > 0).float()
            if c.on is not None:
                gate = gate * _rep(c.on.float(), B).to(out.device)
            return model.pair_imgx[str(k)](out, g_tok, _rep(c.rays, B).to(out.device), gate, model._imgx_pos)
        return hook

    for k in idx:
        model.blocks[k].register_forward_hook(hook_for(k))
    return idx


def set_imgx(model, rays, on=None):
    """rays (B0, n^2, 3) from patch_rays (None = module off); on (B0,) optional per-sample switch (pair dropout)."""
    if not hasattr(model, "_imgx_ctx"):
        return
    model._imgx_ctx.rays, model._imgx_ctx.on = rays, on
