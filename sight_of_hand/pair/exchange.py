"""Geometric feature exchange between the hand and object paths (spec, "New architecture" + "Exchange gating").

After each exchange block k (default every 4th: 3, 7, ..., 27), every sample reads its partner's residual stream at
its own tokens' positions:

    sampled = trilinear(partner's h reshaped to C x 16^3, at this sample's token centres mapped into the partner cube)
    h <- h + U_d D_d LN_d(sampled) * g,     d = this sample's direction (hand reads object / object reads hand)
    g = pair gate (random dropout, box overlap, CFG) * inside-partner-cube * 2 sigmoid(w_d . amodal + b_d)

U_d is zero-initialized and the amodal gate is exactly 1 at init (w = b = 0), so a fresh model is the two-adapter
model without exchange. Tokens are the 16^3 latent cells; a token's position is its cell centre (i + 0.5) / 16 - 0.5
in the crop grid, x slowest (the DiT's token order), mapped crop grid -> camera -> partner crop grid with the crop
records' (R, r, L_n) (sight_of_hand.joint.exchange.grid_to_cam / cam_to_grid). grid_sample takes (x, y, z) as
(W, H, D), and the token grid's dims are (x, y, z) = (D, H, W), so the sample coordinates are 2 * (g_z, g_y, g_x) with
align_corners=False (cell centres).

Per forward: set_exchange(model, grid, gate, amodal) with the per-sample tensors from pair_grids (B0 = the label
batch); a forward batch that is a whole multiple of B0 (CFG concatenation) repeats them.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sight_of_hand.joint.exchange import cam_to_grid, grid_to_cam
from sight_of_hand.pair import HAND, OBJ

RES = 16
N_AMODAL = 3


def cell_centres(res=RES, device=None, dtype=torch.float32):
    ax = (torch.arange(res, device=device, dtype=dtype) + 0.5) / res - 0.5
    return torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)


def partner_index(B, device=None):
    return torch.arange(B, device=device) ^ 1


@torch.no_grad()
def pair_grids(R, r, L, res=RES):
    """Per-sample crop geometry (pairs adjacent): R (B,3,3), r (B,), L (B,) -> grid_sample coordinates of each
    sample's tokens in its partner's cube (B, res^3, 3), and inside (B, res^3) bool."""
    B = R.shape[0]
    assert B % 2 == 0, "pairs: batch must be even"
    g = cell_centres(res, R.device, R.dtype)[None].expand(B, -1, -1)
    p = grid_to_cam(g, R, r, L)
    j = partner_index(B, R.device)
    gp = cam_to_grid(p, R[j], r[j], L[j])
    s = 2.0 * gp
    inside = (s.abs() <= 1.0).all(-1)
    return s[..., [2, 1, 0]].contiguous(), inside


class _Direction(nn.Module):
    def __init__(self, ch, rank):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.down = nn.Linear(ch, rank, bias=False)
        self.up = nn.Linear(rank, ch, bias=False)
        nn.init.zeros_(self.up.weight)
        self.amodal_w = nn.Parameter(torch.zeros(N_AMODAL))
        self.amodal_b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.up(self.down(self.norm(x)))

    def amodal_gate(self, a):
        if a is None:
            return None
        return 2.0 * torch.sigmoid((a * self.amodal_w).sum(-1) + self.amodal_b)


def _fourier(x, n=6):
    f = 2.0 ** torch.arange(n, device=x.device, dtype=x.dtype) * (torch.pi / 4)
    a = x[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class AttnBridge(nn.Module):
    """Windowed cross-attention from a token to its partner's tokens (the 'bridge'), for one direction.

    The point read gives a token what its partner holds at the token's own position; it cannot say where the partner's
    surface is relative to it, which is what correcting a depth error needs. Here each token attends to the w^3 partner
    cells around its mapped position (in the partner's cube), keys and values carrying the cell's offset from that
    position (partner grid cells, continuous) through Fourier features, so the attention weights act as an offset
    detector. Partner tokens are first projected to `dim` (shared over the window) to keep the gather small. Out
    projection zero-initialised: a fresh bridge is the point-read model exactly."""

    def __init__(self, ch, dim=128, heads=4, window=5, n_freq=6):
        super().__init__()
        self.dim, self.heads, self.window = dim, heads, window
        self.nq, self.nk = nn.LayerNorm(ch), nn.LayerNorm(ch)
        self.q = nn.Linear(ch, dim)
        self.kv = nn.Linear(ch, 2 * dim)
        self.pos = nn.Sequential(nn.Linear(6 * n_freq, dim), nn.GELU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.n_freq = n_freq
        w = torch.arange(window) - window // 2
        self.register_buffer("offs", torch.stack(torch.meshgrid(w, w, w, indexing="ij"), -1).reshape(-1, 3),
                             persistent=False)

    def forward(self, x, other, grid, res=RES):
        """x (b, N, C) this direction's tokens, other (b, M=res^3, C) their partners' tokens, grid (b, N, 3) the
        grid_sample coordinates (2 * (g_z, g_y, g_x)) of x's positions in the partner cube -> (b, N, C).
        Under grad the window tensors (b N w^3 dim) are recomputed in backward rather than stored."""
        if torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._forward, x, other, grid, res, use_reentrant=False)
        return self._forward(x, other, grid, res)

    def _forward(self, x, other, grid, res):
        out_dtype, wd = x.dtype, self.q.weight.dtype
        if torch.is_autocast_enabled():
            wd = torch.get_autocast_gpu_dtype() if x.is_cuda else wd
        x, other = x.to(wd), other.to(wd)
        b, N, _ = x.shape
        H, dh, W = self.heads, self.dim // self.heads, self.offs.shape[0]
        u = (grid.float()[..., [2, 1, 0]] / 2 + 0.5) * res - 0.5  # continuous partner cell coords (x, y, z)
        c = u.round().long()
        n = c[:, :, None] + self.offs.to(c.device)  # (b, N, W, 3)
        valid = ((n >= 0) & (n < res)).all(-1)
        nc = n.clamp(0, res - 1)
        flat = (nc[..., 0] * res + nc[..., 1]) * res + nc[..., 2]  # x slowest, as the DiT's token order
        kv = self.kv(self.nk(other))  # (b, M, 2 dim)
        kv = torch.gather(kv, 1, flat.view(b, N * W, 1).expand(-1, -1, 2 * self.dim)).view(b, N, W, 2 * self.dim)
        kv = kv + self.pos(_fourier((n.float() - u[:, :, None]), self.n_freq)).to(kv.dtype)
        k, v = kv.split(self.dim, -1)
        q = self.q(self.nq(x)).view(b, N, H, dh)
        k, v = k.view(b, N, W, H, dh), v.view(b, N, W, H, dh)
        att = torch.einsum("bnhd,bnwhd->bnhw", q, k.to(q.dtype)).float() / dh ** 0.5
        att = att.masked_fill(~valid[:, :, None], -1e4).softmax(-1) * valid.any(-1)[:, :, None, None].float()
        o = torch.einsum("bnhw,bnwhd->bnhd", att.to(v.dtype), v).reshape(b, N, self.dim)
        return self.out(o.to(x.dtype)).to(out_dtype)


class ExchangeBlock(nn.Module):
    """One exchange point: two directions (index HAND = hand reads object, OBJ = object reads hand); with window > 0
    also a cross-attention bridge per direction (AttnBridge), added to the point read under the same gate."""

    def __init__(self, ch, rank=128, window=0, attn_dim=128, attn_heads=4):
        super().__init__()
        self.dirs = nn.ModuleList([_Direction(ch, rank), _Direction(ch, rank)])
        if window:
            self.attn = nn.ModuleList([AttnBridge(ch, attn_dim, attn_heads, window) for _ in range(2)])

    def forward(self, h, labels, grid, gate, amodal=None, res=RES):
        B, N, C = h.shape
        j = partner_index(B, h.device)
        other = h[j].float().transpose(1, 2).reshape(B, C, res, res, res)
        s = F.grid_sample(other, grid.view(B, N, 1, 1, 3).float(), mode="bilinear", padding_mode="zeros",
                          align_corners=False)
        s = s.view(B, C, N).transpose(1, 2)
        out = torch.zeros_like(s)
        g = gate.float()
        for d, mod in enumerate(self.dirs):
            m = labels == d
            if not bool(m.any()):
                continue
            dd = mod(s[m]).float()
            if hasattr(self, "attn"):
                dd = dd + self.attn[d](h[m], h[j][m], grid[m]).float()
            gd = g[m]
            ag = mod.amodal_gate(amodal[m].float()) if amodal is not None else None
            if ag is not None:
                gd = gd * ag
            out[m] = dd * gd[..., None]
        return h + out.to(h.dtype)


class _Ctx:
    def __init__(self):
        self.labels = self.grid = self.gate = self.amodal = None
        self.enabled = True


def _rep(x, B):
    if x is None or x.shape[0] == B:
        return x
    if B % x.shape[0]:
        raise RuntimeError(f"exchange: batch {B} is not a multiple of {x.shape[0]}")
    return x.repeat(B // x.shape[0], *[1] * (x.ndim - 1))


def install(model, every=4, rank=128, first=None, window=0, attn_dim=128, attn_heads=4):
    """Add model.pair_exchange (a ModuleDict keyed by block index) and forward hooks on those blocks.
    Blocks every-1, 2*every-1, ... (3, 7, ..., 27 for 30 blocks and every=4). window > 0 adds the cross-attention
    bridge (AttnBridge, w^3 partner cells) to every exchange block. Returns the block indices."""
    if hasattr(model, "pair_exchange"):
        return [int(k) for k in model.pair_exchange]
    ch = model.model_channels
    first = every - 1 if first is None else first
    idx = list(range(first, len(model.blocks), every))
    dev = next(model.parameters()).device
    model.pair_exchange = nn.ModuleDict({str(k): ExchangeBlock(ch, rank, window, attn_dim, attn_heads).to(dev)
                                         for k in idx})
    model._pair_ctx = _Ctx()

    def hook_for(k):
        def hook(module, args, out):
            c = model._pair_ctx
            if not c.enabled or c.grid is None:
                return out
            B = out.shape[0]
            return model.pair_exchange[str(k)](out, _rep(c.labels, B).to(out.device), _rep(c.grid, B),
                                               _rep(c.gate, B), _rep(c.amodal, B))
        return hook

    for k in idx:
        model.blocks[k].register_forward_hook(hook_for(k))
    return idx


def set_exchange(model, labels, grid, gate, amodal=None, enabled=True):
    c = model._pair_ctx
    c.labels, c.grid, c.gate, c.amodal, c.enabled = labels, grid, gate, amodal, enabled


def boxes_overlap(bh, bo, dilate=1.1):
    """(B,4) x0 y0 x1 y1 boxes -> (B,) bool: do the boxes, each scaled by `dilate` about its centre, intersect?"""
    def grow(b):
        c, h = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]) / 2 * dilate
        return torch.cat([c - h, c + h], 1)
    a, b = grow(bh), grow(bo)
    return (torch.minimum(a[:, 2], b[:, 2]) > torch.maximum(a[:, 0], b[:, 0])) & \
           (torch.minimum(a[:, 3], b[:, 3]) > torch.maximum(a[:, 1], b[:, 1]))


def pair_gate(inside, pair_on):
    """inside (B,N) bool, pair_on (B/2,) bool or float (dropout * box overlap * not-CFG-dropped) -> (B,N) float."""
    return inside.float() * pair_on.float().repeat_interleave(2)[:, None]


# labels of the standard pair layout
def pair_labels(n_pairs, device=None):
    return torch.tensor([HAND, OBJ], device=device).repeat(n_pairs)


class EstimateIn(nn.Module):
    """Stage 1.2 (grounding) input: each part's first-pass stage 1 latent (B, 8, 16^3, the shape estimate) added to
    its input tokens, cell by cell, through a zero-initialised MLP: a fresh module leaves the model unchanged."""

    def __init__(self, in_ch, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_ch, ch), nn.GELU(), nn.Linear(ch, ch))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, est):
        return self.net(est.flatten(2).transpose(1, 2).to(self.net[0].weight.dtype))


def _sincos(p, d, fmax=4.0):
    """Sin-cos code of 3D positions p (..., 3) -> (..., d)."""
    k = d // 6
    f = torch.exp(torch.linspace(0, fmax, k, device=p.device, dtype=torch.float32))
    a = (p.float()[..., :, None] * f * 2 * torch.pi).flatten(-2)
    e = torch.cat([a.sin(), a.cos()], -1)
    return torch.cat([e, e.new_zeros(*e.shape[:-1], d - e.shape[-1])], -1)


class _CrossLayer(nn.Module):
    """Pre-norm cross-attention (queries: this part's tokens, keys / values: the partner's) + MLP."""

    def __init__(self, d, heads):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, other, pq, pk):
        q, k = self.nq(x) + pq, self.nk(other) + pk
        x = x + self.attn(q, k, self.nk(other), need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class GhostNet(nn.Module):
    """Stage 1.2 depth-deconvolution input. Each part's packed 64^3 occupancy (pack_occ: 64 sub-voxels per 16^3 token
    cell; the object's blurred over its depth uncertainty by ghost_volume, the hand's sharp) becomes 16^3 tokens,
    conditioned on the blur width sigma (the coarse head's calibrated uncertainty, which also carries its touch /
    hover signal) and the part. Layers alternate self-attention within a part and cross-attention to the partner's
    tokens, with both sides' positions in the partner's cube (pair_grids: this part's token centres mapped there, the
    partner's own cell centres): a learned correlation of the object's blurred placements against the hand. The
    tokens are added, cell by cell, to the DiT's input tokens and after each injection block through zero-initialised
    projections: a fresh module leaves the model unchanged."""

    def __init__(self, ch, blocks, d=256, depth=2, heads=8, n=16):
        super().__init__()
        self.inp = nn.Linear(64, d)
        self.register_buffer("cells", cell_centres(n), persistent=False)
        self.pos = nn.Linear(d, d)
        self.cond = nn.Sequential(nn.Linear(16 + 2, d), nn.GELU(), nn.Linear(d, d))
        self.selfs = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu",
                                                               batch_first=True, norm_first=True)
                                    for _ in range(depth)])
        self.cross = nn.ModuleList([_CrossLayer(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.inject = nn.ModuleDict({k: nn.Linear(d, ch) for k in ["in"] + [str(b) for b in blocks]})
        for m in self.inject.values():
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, occ, sigma, part, grid):
        """occ (B, 64, 16^3) packed occupancy, sigma (B,) log-depth blur sd (0 = sharp), part (B,) 0 hand / 1 object,
        grid (B, 16^3, 3) pair_grids' coordinates of each sample's tokens in its partner's cube (pairs adjacent)
        -> tokens (B, 16^3, d)."""
        wd = self.inp.weight.dtype
        B, d = occ.shape[0], self.inp.out_features
        own = self.cells.to(occ.device)[None].expand(B, -1, -1)
        in_partner = grid[..., [2, 1, 0]].float() / 2.0  # back to (x, y, z) cube coordinates in [-0.5, 0.5]
        p_own = self.pos(_sincos(own, d).to(wd))
        p_q = self.pos(_sincos(in_partner, d).to(wd))
        x = self.inp(occ.flatten(2).transpose(1, 2).to(wd)) + p_own
        ls = torch.log(sigma.float().clamp_min(1e-3)).view(-1, 1)
        fr = torch.exp(torch.linspace(0, 3, 8, device=ls.device)).view(1, -1)
        c = torch.cat([torch.sin(ls * fr), torch.cos(ls * fr), (sigma.float() > 0).view(-1, 1).float(),
                       part.float().view(-1, 1)], -1)
        x = x + self.cond(c.to(wd))[:, None]
        j = partner_index(B, occ.device)
        for sa, ca in zip(self.selfs, self.cross):
            x = sa(x)
            x = ca(x, x[j], p_q, p_own[j])  # this part, placed in the partner's cube, attends to the partner
        return self.norm(x)


def install_estimate(model, ghost=False, every=4):
    """Add model.pair_estimate (EstimateIn) and a forward hook on the input layer that adds the estimate set by
    set_estimate (None: nothing added). ghost=True also adds model.pair_ghost (GhostNet) and hooks that add its
    tokens at the input and after blocks every-1, 2*every-1, ... (as the exchange); set by set_ghost. Idempotent."""
    dev = next(model.parameters()).device
    if ghost and not hasattr(model, "pair_ghost"):
        blocks = list(range(every - 1, len(model.blocks), every))
        model.pair_ghost = GhostNet(model.model_channels, blocks).to(dev)
        model._ghost, model._gtok = None, None

        def block_hook(k):
            def hook(module, args, out):
                t = model._gtok
                if t is None:
                    return out
                return out + model.pair_ghost.inject[str(k)](_rep(t, out.shape[0])).to(out.dtype)
            return hook

        for b in blocks:
            model.blocks[b].register_forward_hook(block_hook(b))
    if hasattr(model, "pair_estimate"):
        return
    model.pair_estimate = EstimateIn(model.in_channels, model.model_channels).to(dev)
    model._est = None

    def hook(module, args, out):
        e, g = model._est, getattr(model, "_ghost", None)
        if e is not None:
            out = out + model.pair_estimate(_rep(e, out.shape[0]).to(out.device)).to(out.dtype)
        if g is not None and hasattr(model, "pair_ghost"):
            occ, sig, part, grid = g
            model._gtok = model.pair_ghost(occ.to(out.device), sig.to(out.device), part.to(out.device),
                                           grid.to(out.device))
            out = out + model.pair_ghost.inject["in"](_rep(model._gtok, out.shape[0])).to(out.dtype)
        else:
            model._gtok = None
        return out

    model.input_layer.register_forward_hook(hook)


def set_ghost(model, occ, sigma=None, grid=None, part=None):
    """occ (B, 64, 16^3) packed occupancy (pack_occ), sigma (B,) blur sd, grid (B, 16^3, 3) pair_grids' partner-cube
    coordinates, part (B,) 0 hand / 1 object (default alternating); occ None: off. B is the pair batch (hand, object
    alternating); CFG / seed repeats are tiled."""
    if occ is None:
        model._ghost, model._gtok = None, None
        return
    B = occ.shape[0]
    if part is None:
        part = torch.arange(B, device=occ.device) % 2
    model._ghost = (occ, sigma, part, grid)


def rescale_occ(occ, s, L):
    """occ (P,D,D,D) occupancy in a crop's grid; the same points seen from the crop placed at depth r / s (s = r_true /
    r_used): normalized crop coordinates q -> s q, a scaling about the camera centre (nearest neighbour)."""
    P, D = occ.shape[0], occ.shape[-1]
    g = cell_centres(D, device=occ.device).view(1, D, D, D, 3).expand(P, -1, -1, -1, -1)
    s5, L5 = s.view(P, 1, 1, 1).float(), L.view(P, 1, 1, 1).float()
    src = torch.stack([g[..., 0] / s5, g[..., 1] / s5, (1.0 - (1.0 - g[..., 2] * L5) / s5) / L5], -1)
    grid = torch.stack([src[..., 2], src[..., 1], src[..., 0]], -1) * 2.0  # grid_sample (x, y, z) = (k, j, i)
    return F.grid_sample(occ[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]


def ghost_volume(occ, L, sigma, n=9):
    """The depth-blurred ('ghost') occupancy of a part placed at an uncertain depth: the mean over log-depth errors
    delta ~ N(0, sigma) (n points over +-2 sigma) of occ seen from a crop at r e^delta. occ (P,D,D,D), L (P,), sigma
    a float or (P,) -> (P,D,D,D) in [0, 1]. sigma 0: occ unchanged."""
    P = occ.shape[0]
    sig = torch.as_tensor(sigma, device=occ.device, dtype=torch.float32).expand(P) if not torch.is_tensor(sigma) or \
        sigma.dim() == 0 else sigma.to(occ.device).float()
    z = torch.linspace(-2.0, 2.0, n, device=occ.device)
    w = torch.exp(-0.5 * z ** 2)
    w = w / w.sum()
    out = torch.zeros(occ.shape, device=occ.device)
    for zj, wj in zip(z, w):
        out = out + wj * rescale_occ(occ, torch.exp(zj * sig), L)
    return out


def pack_occ(p, f=4):
    """(B, D, D, D) -> (B, f^3, D/f, D/f, D/f): each 16^3 token cell gets its f^3 sub-voxels as channels."""
    B, D = p.shape[0], p.shape[-1]
    n = D // f
    return p.reshape(B, n, f, n, f, n, f).permute(0, 2, 4, 6, 1, 3, 5).reshape(B, f ** 3, n, n, n)


def set_estimate(model, est):
    model._est = est
