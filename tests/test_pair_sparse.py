"""Paired stage 2 (sight_of_hand.pair.sparse), CPU: per-token slot gating, slot = single-part LoRA, exchange is zero at
init, reads only the own partner, and maps cells through the crop records."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from sight_of_hand.b0 import lora  # noqa: E402
from sight_of_hand.pair import HAND, OBJ  # noqa: E402
from sight_of_hand.pair import gated_lora as GL  # noqa: E402
from sight_of_hand.pair import sparse as PS  # noqa: E402

RES = 8


class Sp:
    """Stand-in for pixal3d's SparseTensor: .feats, .coords, .replace."""
    def __init__(self, feats, coords):
        self.feats, self.coords = feats, coords

    def replace(self, f):
        return Sp(f, self.coords)


class SparseLinear(nn.Linear):
    def forward(self, x):
        return x.replace(super().forward(x.feats))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.to_qkv = nn.Linear(c, c)
        self.to_kv = nn.Linear(c, c)
        self.mlp = SparseLinear(c, c)

    def forward(self, x, ctx):
        h = x.replace(self.to_qkv(x.feats))
        kv = self.to_kv(ctx)  # (B, L, C): sample rows
        b = x.coords[:, 0].long()
        h = h.replace(h.feats + kv.mean(1)[b])
        return x.replace(x.feats + self.mlp(h).feats)


class Toy(nn.Module):
    def __init__(self, c=16, nb=4):
        super().__init__()
        self.model_channels, self.resolution = c, RES
        self.input_layer = SparseLinear(8, c)
        self.blocks = nn.ModuleList([Block(c) for _ in range(nb)])
        self.out_layer = SparseLinear(c, 8)

    def forward(self, x, ctx):
        h = self.input_layer(x)
        for blk in self.blocks:
            h = blk(h, ctx)
        return self.out_layer(h)


def batch(n_pairs=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    cs, fs = [], []
    for i in range(2 * n_pairs):
        c = torch.unique(torch.randint(0, RES, (12, 3), generator=g), dim=0)
        cs.append(torch.cat([torch.full((len(c), 1), i), c], 1).int())
        fs.append(torch.randn(len(c), 8, generator=g))
    ctx = torch.randn(2 * n_pairs, 3, 16, generator=g)
    return Sp(torch.cat(fs), torch.cat(cs)), ctx


def identity_geo(B):
    R = torch.eye(3).expand(B, 3, 3).clone()
    return R, torch.full((B,), 1.0), torch.full((B,), 0.3)


def randomize(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n or ".up." in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


def test_slot_equals_single_part_lora():
    torch.manual_seed(0)
    base = Toy()
    single = {p: Toy() for p in ("hand", "obj")}
    for p, m in single.items():
        m.load_state_dict(base.state_dict())
        lora.inject(m, 4, 4)
        randomize(m, seed=3 if p == "hand" else 4)
    paired = Toy()
    paired.load_state_dict(base.state_dict())
    PS.inject(paired, 4, 4)
    for p, m in single.items():
        GL.load_slot(paired, lora.lora_state_dict(m), p)
    x, ctx = batch()
    labels = GL.torch.tensor([HAND, OBJ, HAND, OBJ])
    PS.set_pair(paired, labels, x.coords)
    y = paired(x, ctx).feats
    b = x.coords[:, 0].long()
    for p, lab in (("hand", HAND), ("obj", OBJ)):
        yp = single[p](x, ctx).feats
        sel = labels[b] == lab
        assert torch.allclose(y[sel], yp[sel], atol=1e-5)


def test_exchange_zero_at_init_and_partner_only():
    torch.manual_seed(0)
    m = Toy()
    PS.inject(m, 4, 4)
    PS.install(m, every=2, rank=8, scales=(1, 3))
    x, ctx = batch()
    B = 4
    labels = torch.tensor([HAND, OBJ, HAND, OBJ])
    R, r, Ln = identity_geo(B)
    gate = torch.ones(B)
    PS.set_pair(m, labels, x.coords, R, r, Ln, gate)
    y_on = m(x, ctx).feats
    PS.set_pair(m, labels, x.coords, enabled=False)
    y_off = m(x, ctx).feats
    assert torch.allclose(y_on, y_off)  # U zero-init
    randomize(m)
    PS.set_pair(m, labels, x.coords, R, r, Ln, gate)
    y0 = m(x, ctx).feats
    b = x.coords[:, 0].long()
    x2 = x.replace(x.feats.clone())
    x2.feats[b == 3] += 5.0  # perturb pair 1's object
    y1 = m(x2, ctx).feats
    assert torch.allclose(y0[b == 0], y1[b == 0], atol=1e-5)  # pair 0 untouched
    assert torch.allclose(y0[b == 1], y1[b == 1], atol=1e-5)
    assert not torch.allclose(y0[b == 2], y1[b == 2], atol=1e-4)  # pair 1's hand reads it
    PS.set_pair(m, labels, x.coords, R, r, Ln, torch.tensor([1.0, 1.0, 0.0, 0.0]))
    y2 = m(x2, ctx).feats
    PS.set_pair(m, labels, x.coords, enabled=False)
    y3 = m(x2, ctx).feats
    assert torch.allclose(y2[b >= 2], y3[b >= 2], atol=1e-5)  # gate 0 = no exchange for pair 1


def test_token_geometry_identity_and_shift():
    B = 2
    R, r, Ln = identity_geo(B)
    c = torch.tensor([[0, 2, 3, 4], [1, 5, 1, 0]]).int()
    idx, w = PS.token_geometry(c, R, r, Ln, RES)
    # identical crops: each token lands on its own cell centre in the partner grid, weight 1 on one corner
    assert torch.allclose(w.max(1).values, torch.ones(2))
    k = idx[torch.arange(2), w.argmax(1)]
    exp = [((1 * RES + 2) * RES + 3) * RES + 4, ((0 * RES + 5) * RES + 1) * RES + 0]
    assert k.tolist() == exp
    # object cube twice as large (L 0.6 vs 0.3), same centre: a hand cell centre g lands at g / 2 in the object grid;
    # the weights reproduce the continuous index (trilinear is exact on linear functions)
    Ln2 = torch.tensor([0.3, 0.6])
    c = torch.tensor([[0, 1, 2, 6], [0, 4, 4, 3], [1, 0, 0, 0]]).int()
    idx, w = PS.token_geometry(c, R, r, Ln2, RES)
    for t in range(2):
        g = (c[t, 1:].double() + 0.5) / RES - 0.5
        u = (g / 2 + 0.5) * RES - 0.5
        k = idx[t]
        cell = torch.stack([(k // RES ** 2) % RES, (k // RES) % RES, k % RES], 1).double()
        assert (k // RES ** 3 == 1).all()  # partner sample
        assert torch.allclose((w[t].double()[:, None] * cell).sum(0), u, atol=1e-5)
    # the object token at the object grid's corner maps outside the smaller hand cube: no valid corner
    assert (idx[2] == -1).all() and float(w[2].sum()) == 0.0
