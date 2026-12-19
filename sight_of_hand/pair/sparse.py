"""Paired stage 2 (Pixal3D shape 512, a sparse DiT over the 32^3 cells of each part's crop): gated hand/object LoRA
slots selected per token, a part embedding, and a geometric exchange between the two parts of a pair. The sparse
counterpart of gated_lora + exchange (stage 1).

Batch layout: pairs, sample i's partner is i ^ 1 ([hand_0, obj_0, hand_1, obj_1, ...]); a SparseTensor's coords[:, 0] is
the sample index. Classifier-free guidance runs the conditioned and unconditioned passes as separate forwards (no
sparse concatenation), each with its own set_pair call.

Gated LoRA. The targets are sight_of_hand.b0.lora's (so a single-part shape512 LoRA loads into one slot key for key).
Inside a sparse block a target Linear sees either token rows (sparse feats: self-attention qkv/out, cross-attention q,
proj_linear, MLP, input/output layers) or sample rows (the dense global image tokens into cross-attention kv). The
mask is picked by the leading size: the token count (always larger than the batch) or the batch size.

Exchange, after blocks every-1, 2*every-1, ... (3, 7, ..., 27 of 30):
    partner tokens -> D_d LN_d(h) (rank r) scattered with an occupancy channel into the partner's dense 32^3 grid;
    neighbourhood means over k^3 cells for k in SCALES (reach about 0, 1 and 2 cells, 1.7 cm per cell at 512);
    each reader token samples every scale trilinearly at its own cell centre mapped into the partner's crop grid
    (crop records: sight_of_hand.joint.exchange.grid_to_cam / cam_to_grid), occupancy-normalized features + occupancy;
    h <- h + U_d [samples] * g,  g = pair gate (dropout, box overlap, not CFG-dropped).
U_d is zero-initialized: a fresh model is the two-slot model without exchange.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sight_of_hand.b0 import lora as L
from sight_of_hand.joint.exchange import cam_to_grid, grid_to_cam
from sight_of_hand.pair import PARTS
from sight_of_hand.pair import gated_lora as GL

RES = 32
SCALES = (1, 3, 5)


class _TokParts:
    """Per-forward part labels: per sample (B,) and per token (N,)."""

    def __init__(self):
        self.labels = None
        self.tok = None

    def set(self, labels, batch_idx):
        self.labels = labels
        self.tok = labels[batch_idx.long()]

    def masks(self, n, device, dtype):
        if self.labels is None:
            raise RuntimeError("sparse gated LoRA: call set_pair before the forward")
        if self.tok is not None and n == self.tok.shape[0]:
            lab = self.tok
        elif n % self.labels.shape[0] == 0 and n < (self.tok.shape[0] if self.tok is not None else n + 1):
            lab = self.labels.repeat(n // self.labels.shape[0])
        else:
            raise RuntimeError(f"sparse gated LoRA: leading size {n} is neither the token count "
                               f"{None if self.tok is None else self.tok.shape[0]} nor a batch multiple")
        lab = lab.to(device)
        return [(lab == i).to(dtype) for i in range(len(PARTS))]


class SparseGatedLoRALinear(GL.GatedLoRALinear):
    def forward(self, x):
        if hasattr(x, "feats") and hasattr(x, "replace"):
            return x.replace(super().forward(x.feats))
        return super().forward(x)


def inject(model, rank=32, alpha=32, include=L.DEFAULT_INCLUDE, exclude=L.DEFAULT_EXCLUDE):
    names = L._targets(model, include, exclude)
    if not names:
        raise ValueError("no LoRA targets matched")
    state = _TokParts()
    model._pair_parts = state
    for n in names:
        L._set(model, n, SparseGatedLoRALinear(model.get_submodule(n), rank, alpha, state))
    return names


def token_geometry(coords, R, r, Ln, res=RES):
    """coords (N, 4) int (sample, x, y, z); per-sample crop records R (B,3,3), r (B,), L_n (B,) with pairs adjacent ->
    for every token, the 8 trilinear corners of its cell centre in the partner's grid: flat indices into a
    (B * res^3) table (-1 outside) and weights (N, 8)."""
    b = coords[:, 0].long()
    j = b ^ 1
    g = (coords[:, 1:].float() + 0.5) / res - 0.5
    p = grid_to_cam(g[:, None], R[b].float(), r[b].float(), Ln[b].float())
    gp = cam_to_grid(p, R[j].float(), r[j].float(), Ln[j].float())[:, 0]
    u = (gp + 0.5) * res - 0.5  # continuous cell index (cell i's centre at i)
    i0 = torch.floor(u)
    f = u - i0
    i0 = i0.long()
    idx, w = [], []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ii = i0 + torch.tensor([dx, dy, dz], device=coords.device)
                ok = ((ii >= 0) & (ii < res)).all(1)
                ww = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                      * (f[:, 2] if dz else 1 - f[:, 2]))
                flat = ((j * res + ii[:, 0]) * res + ii[:, 1]) * res + ii[:, 2]
                idx.append(torch.where(ok, flat, torch.full_like(flat, -1)))
                w.append(torch.where(ok, ww, torch.zeros_like(ww)))
    return torch.stack(idx, 1), torch.stack(w, 1)


class _Direction(nn.Module):
    def __init__(self, ch, rank, n_scales):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.down = nn.Linear(ch, rank, bias=False)
        self.up = nn.Linear(n_scales * (rank + 1), ch, bias=False)
        nn.init.zeros_(self.up.weight)


class SparseExchangeBlock(nn.Module):
    """One exchange point; dirs[HAND] = the hand reads the object, dirs[OBJ] = the object reads the hand."""

    def __init__(self, ch, rank=128, scales=SCALES, res=RES):
        super().__init__()
        self.rank, self.scales, self.res = rank, tuple(scales), res
        self.dirs = nn.ModuleList([_Direction(ch, rank, len(self.scales)) for _ in PARTS])

    def forward(self, h, ctx):
        feats, coords = h.feats, h.coords
        B, res, r = ctx.labels.shape[0], self.res, self.rank
        b = coords[:, 0].long()
        lab = ctx.labels[b]
        out = torch.zeros(feats.shape, device=feats.device, dtype=torch.float32)
        for d, mod in enumerate(self.dirs):
            rd, src = lab == d, lab != d
            if not bool(rd.any()) or not bool(src.any()):
                continue
            cs = coords[src].long()
            vals = torch.cat([mod.down(mod.norm(feats[src].float())), torch.ones(len(cs), 1, device=feats.device)], 1)
            flat = ((cs[:, 0] * res + cs[:, 1]) * res + cs[:, 2]) * res + cs[:, 3]
            table = torch.zeros(B * res ** 3, r + 1, device=feats.device).index_add(0, flat, vals)
            dense = table.view(B, res, res, res, r + 1).permute(0, 4, 1, 2, 3)
            idx, w = ctx.corners[rd], ctx.weights[rd]
            parts = []
            for k in self.scales:
                g = dense if k == 1 else F.avg_pool3d(dense, k, 1, k // 2)
                gt = g.permute(0, 2, 3, 4, 1).reshape(B * res ** 3, r + 1)
                s = (gt[idx.clamp(min=0)] * w[..., None]).sum(1)
                occ = s[:, r:]
                parts += [s[:, :r] / occ.clamp(min=1e-3) * (occ > 1e-3), occ]
            gd = ctx.gate[b[rd]].float()
            out[rd] = mod.up(torch.cat(parts, 1)) * gd[:, None]
        return h.replace(feats + out.to(feats.dtype))


class _Ctx:
    def __init__(self):
        self.labels = self.corners = self.weights = self.gate = None
        self.enabled = True


def install(model, every=4, rank=128, scales=SCALES, first=None):
    """model.pair_exchange (ModuleDict by block index) + forward hooks. Returns the block indices."""
    if hasattr(model, "pair_exchange"):
        return [int(k) for k in model.pair_exchange]
    ch = model.model_channels
    first = every - 1 if first is None else first
    idx = list(range(first, len(model.blocks), every))
    dev = next(model.parameters()).device
    model.pair_exchange = nn.ModuleDict({str(k): SparseExchangeBlock(ch, rank, scales, model.resolution).to(dev)
                                         for k in idx})
    model._pair_ctx = _Ctx()

    def hook_for(k):
        def hook(module, args, out):
            c = model._pair_ctx
            if not c.enabled or c.corners is None:
                return out
            if out.feats.shape[0] != c.corners.shape[0]:
                raise RuntimeError("exchange: token count differs from set_pair's coords")
            return model.pair_exchange[str(k)](out, c)
        return hook

    for k in idx:
        model.blocks[k].register_forward_hook(hook_for(k))
    return idx


def set_pair(model, labels, coords, R=None, r=None, Ln=None, gate=None, enabled=True):
    """Before each forward: labels (B,) per sample, the input's coords (N, 4); crop records and the per-sample pair
    gate (B,) for the exchange (omit them, or enabled=False, for slots only)."""
    model._pair_parts.set(labels, coords[:, 0])
    c = getattr(model, "_pair_ctx", None)
    if c is None:
        return
    c.enabled = enabled and gate is not None
    c.labels, c.gate = labels, gate
    if c.enabled:
        c.corners, c.weights = token_geometry(coords, R, r, Ln, model.resolution)
    else:
        c.corners = c.weights = None


def clear(model):
    c = getattr(model, "_pair_ctx", None)
    if c is not None:
        c.labels = c.corners = c.weights = c.gate = None
