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


class ExchangeBlock(nn.Module):
    """One exchange point: two directions (index HAND = hand reads object, OBJ = object reads hand)."""

    def __init__(self, ch, rank=128):
        super().__init__()
        self.dirs = nn.ModuleList([_Direction(ch, rank), _Direction(ch, rank)])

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


def install(model, every=4, rank=128, first=None):
    """Add model.pair_exchange (a ModuleDict keyed by block index) and forward hooks on those blocks.
    Blocks every-1, 2*every-1, ... (3, 7, ..., 27 for 30 blocks and every=4). Returns the block indices."""
    if hasattr(model, "pair_exchange"):
        return [int(k) for k in model.pair_exchange]
    ch = model.model_channels
    first = every - 1 if first is None else first
    idx = list(range(first, len(model.blocks), every))
    dev = next(model.parameters()).device
    model.pair_exchange = nn.ModuleDict({str(k): ExchangeBlock(ch, rank).to(dev) for k in idx})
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
