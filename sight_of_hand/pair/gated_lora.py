"""Gated LoRA: two rank-r adapters per target Linear (hand, object); each sample uses the one its part label picks.

    y = W x + s * (m_hand * B_h A_h x + m_obj * B_o A_o x),   m = one-hot part label per sample (spec, "Gated LoRA")

Targets are exactly sight_of_hand.b0.lora's (every Linear in the blocks + input_layer + out_layer), so a single-part
LoRA checkpoint (C1 hand, C1-box object) loads into one slot key for key: `x.lora_A` -> `x.lora_A_hand`. Parameter
names keep the substrings `lora_A` / `lora_B`, so the trainer patches that select trainable tensors by name carry them.

The part label is set per forward with `set_parts(model, parts)` (a (B,) long tensor, 0 = hand, 1 = object,
-1 = stock Pixal3D: both adapters and the part embedding off, so one model copy also serves stock passes). A batch
larger than the label vector by a whole factor (CFG: conditioned + unconditioned concatenated) repeats the labels.
Every target Linear sees the batch on dim 0 (tokens, image features, projection features), so the mask broadcasts
over the trailing dims. Both adapters run on the whole batch and are masked: at rank 32 that costs ~2% of the base.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sight_of_hand.b0 import lora as L
from sight_of_hand.pair import PARTS


class _Parts:
    """Shared per-forward state: the (B,) part labels."""

    def __init__(self):
        self.labels = None

    def masks(self, B, device, dtype):
        lab = self.labels
        if lab is None:
            raise RuntimeError("gated LoRA: call set_parts(model, labels) before the forward")
        if B != lab.shape[0]:
            if B % lab.shape[0]:
                raise RuntimeError(f"gated LoRA: batch {B} is not a multiple of {lab.shape[0]} part labels")
            lab = lab.repeat(B // lab.shape[0])
        lab = lab.to(device)
        return [(lab == i).to(dtype) for i in range(len(PARTS))]


class GatedLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, state: _Parts):
        super().__init__()
        self.base = base
        self.rank, self.alpha, self.scale = rank, alpha, alpha / rank
        self._state = [state]  # in a list: not a submodule
        dev = base.weight.device
        for p in PARTS:
            A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            setattr(self, f"lora_A_{p}", A)
            setattr(self, f"lora_B_{p}", nn.Parameter(torch.zeros(base.out_features, rank, device=dev,
                                                                  dtype=torch.float32)))

    weight = property(lambda self: self.base.weight)
    bias = property(lambda self: self.base.bias)
    in_features = property(lambda self: self.base.in_features)
    out_features = property(lambda self: self.base.out_features)

    def forward(self, x):
        y = F.linear(x, self.base.weight, self.base.bias)
        dt = L._autocast_dtype(x)
        xd = x.to(dt)
        ms = self._state[0].masks(x.shape[0], x.device, dt)
        h = 0
        for p, m in zip(PARTS, ms):
            A, B = getattr(self, f"lora_A_{p}"), getattr(self, f"lora_B_{p}")
            d = F.linear(F.linear(xd, A.to(dt)), B.to(dt))
            h = h + d * m.view(-1, *[1] * (x.ndim - 1))
        return y + (h * self.scale).to(y.dtype)


def inject(model, rank=32, alpha=32, include=L.DEFAULT_INCLUDE, exclude=L.DEFAULT_EXCLUDE):
    """Wrap the LoRA targets of a stock model (no LoRA yet). Returns the target names."""
    names = L._targets(model, include, exclude)
    if not names:
        raise ValueError("no LoRA targets matched")
    state = _Parts()
    model._pair_parts = state
    for n in names:
        L._set(model, n, GatedLoRALinear(model.get_submodule(n), rank, alpha, state))
    return names


def set_parts(model, labels):
    model._pair_parts.labels = labels


def slot_state_dict(single_sd, part):
    """A single-part LoRA state dict (keys `<module>.lora_A|B`) -> keys of that part's slot."""
    out = {}
    for k, v in single_sd.items():
        if k.endswith(".lora_A") or k.endswith(".lora_B"):
            out[f"{k}_{part}"] = v
    return out


def load_slot(model, single_sd, part, strict=True):
    sd = slot_state_dict(single_sd, part)
    own = {k for k in model.state_dict() if k.endswith(f"_{part}") and ("lora_A" in k or "lora_B" in k)}
    missing, extra = own - set(sd), set(sd) - own
    if strict and (missing or extra):
        raise KeyError(f"{part} slot: missing {sorted(missing)[:4]}, unexpected {sorted(extra)[:4]}")
    model.load_state_dict(sd, strict=False)
    return len(sd)


def export_slot(model, part):
    """The slot as a single-part LoRA state dict (loadable by sight_of_hand.b0.lora.load_lora)."""
    suf = f"_{part}"
    return {k[:-len(suf)]: v.detach().cpu() for k, v in model.state_dict().items()
            if k.endswith(suf) and (k[:-len(suf)].endswith(".lora_A") or k[:-len(suf)].endswith(".lora_B"))}


class PartEmbedding(nn.Module):
    """A learned (zero-init) part vector added to the timestep embedding, so the label also reaches the layers without
    an adapter (adaLN modulation). Installed by wrapping model.t_embedder."""

    def __init__(self, t_embedder, dim, state: _Parts):
        super().__init__()
        self.inner = t_embedder
        self.pair_part_emb = nn.Parameter(torch.zeros(len(PARTS), dim, device=next(t_embedder.parameters()).device))
        self._state = [state]

    def forward(self, t):
        e = self.inner(t)
        lab = self._state[0].labels
        if lab is None:
            return e
        if e.shape[0] != lab.shape[0]:
            lab = lab.repeat(e.shape[0] // lab.shape[0])
        lab = lab.to(e.device)
        keep = (lab >= 0).to(e.dtype)[:, None]  # label -1: stock model (no adapter, no part vector)
        return e + self.pair_part_emb.to(e.dtype)[lab.clamp(min=0)] * keep


def add_part_embedding(model):
    if not isinstance(model.t_embedder, PartEmbedding):
        model.t_embedder = PartEmbedding(model.t_embedder, model.model_channels, model._pair_parts)
    return model.t_embedder
