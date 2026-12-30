"""Depth-free image cross-attention between the hand and object paths of the paired stage 1 model.

The geometric exchange (exchange.py) reads the partner's residual stream at this sample's token positions mapped into
the partner cube, which needs both crop depths; with a learned object depth that mapping is only as good as the depth.
This module needs no depth: after each hooked block every token cross-attends to the partner crop's image features,
the partner's projected DINO conditioning cond["proj"] (B, 16^3, D: per partner cell, the DINO feature at the crop
pixel that cell projects to, already computed for the forward; cond["global"] is only CLS + registers), with

    keys/values = W(LN(partner proj token)) + PE(camera ray through that partner cell, in this sample's cube axes)
    queries     = W(LN(h)) + PE(this token's cell centre in its own cube)
    h <- h + U attn(q, k, v) * g,     U zero-initialized, so a fresh install is the model without it

A partner cell's ray is known without either depth: its centre in the partner's normalized crop camera is
(g_x L_n, -g_y L_n, 1 - g_z L_n) (sight_of_hand.joint.exchange.grid_to_cam at r = 1), camera frame q R_partner
(q = R p), this sample's crop frame R_own p, grid axes (x, -y, -z), normalized. g is 1 unless the partner's
conditioning is all zero (CFG-dropped / unconditional rows) or the pair is switched off (set_imgx on).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sight_of_hand.pair.exchange import _fourier, _rep, cell_centres, partner_index

@torch.no_grad()
def patch_rays(R, L):
    """R (B,3,3), L (B,) crop rotations / cube sides, pairs adjacent -> (B, 16^3, 3): unit direction of the camera
    ray through each of the partner's cells (token order, x slowest), in this sample's grid axes."""
    B = R.shape[0]
    j = partner_index(B, R.device)
    g = cell_centres(device=R.device, dtype=R.dtype)[None]
    Lp = L[j].view(B, 1)
    d = torch.stack([g[..., 0] * Lp, -g[..., 1] * Lp, 1.0 - g[..., 2] * Lp], -1)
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
        self.out = nn.Linear(d, ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.nf = nf

    def forward(self, h, ctx, rays, gate, pos):
        """h (B,N,C) tokens, ctx (B,M,Cc) each sample's own projected image features, rays (B,M,3) the partner
        cells' rays in this sample's grid axes, gate (B,), pos (N,3) token cell centres."""
        B, N, C = h.shape
        j = partner_index(B, h.device)
        c = ctx[j].float()
        if c.shape[1] != rays.shape[1]:
            raise RuntimeError(f"img xattn: {c.shape[1]} context tokens != {rays.shape[1]} rays")
        kv = self.kv(self.nk(c))
        pe = self.kpe(_fourier(rays.float(), self.nf))
        k, v = (kv[..., :self.d] + pe), kv[..., self.d:]
        q = self.q(self.nq(h.float())) + self.qpe(_fourier(pos.float(), self.nf))[None]
        sh = lambda x: x.view(B, -1, self.heads, self.d // self.heads).transpose(1, 2)
        o = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(1, 2).reshape(B, N, self.d)
        return h + (self.out(o) * gate.float().view(B, 1, 1)).to(h.dtype)


class _ICtx:
    def __init__(self):
        self.rays = self.on = None


def install(model, every=4, first=None, d=256, heads=8, ctx=None):
    """Add model.pair_imgx (ModuleDict keyed by block index; blocks every-1, 2*every-1, ...) and forward hooks that
    read each block's cond argument (projected image features). ctx: their width (default: proj_linear's input).
    Returns the block indices."""
    if hasattr(model, "pair_imgx"):
        return [int(k) for k in model.pair_imgx]
    if not ctx:  # the projected features' width: the input of the blocks' own proj_linear (Pixal3D ProjectAttention)
        ins = {m.proj_linear.in_features for m in model.modules() if isinstance(getattr(m, "proj_linear", None), nn.Linear)}
        if len(ins) != 1:
            raise RuntimeError(f"img xattn: cannot infer the proj feature width (proj_linear inputs {ins}); pass ctx")
        ctx = ins.pop()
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
            g_tok = cond["proj"] if isinstance(cond, dict) else cond[1]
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
    """rays (B0, 16^3, 3) from patch_rays (None = module off); on (B0,) optional per-sample switch (pair dropout)."""
    if not hasattr(model, "_imgx_ctx"):
        return
    model._imgx_ctx.rays, model._imgx_ctx.on = rays, on
