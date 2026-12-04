"""Paired Pixal3D pieces (sight_of_hand.pair): gated LoRA, part embedding, exchange geometry and hooks. CPU."""
import numpy as np
import torch
import torch.nn as nn

from sight_of_hand.b0 import lora as L
from sight_of_hand.pair import HAND, OBJ
from sight_of_hand.pair import exchange as X
from sight_of_hand.pair import gated_lora as GL


class Toy(nn.Module):
    """Pixal3D-shaped toy: t_embedder, blocks with a Linear, input/out layers, model_channels."""

    def __init__(self, ch=32, nblocks=8):
        super().__init__()
        self.model_channels = ch
        self.t_embedder = nn.Sequential(nn.Linear(1, ch))
        self.input_layer = nn.Linear(8, ch)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(ch, ch), nn.GELU()) for _ in range(nblocks)])
        self.out_layer = nn.Linear(ch, 8)

    def forward(self, x, t):
        h = self.input_layer(x) + self.t_embedder(t[:, None])[:, None]
        for b in self.blocks:
            h = h + b(h)
        return self.out_layer(h)


def _single(seed, ch=32):
    torch.manual_seed(seed)
    m = Toy(ch)
    L.inject(m, 4, 4)
    for n, p in m.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.1)
    return m


def test_gated_lora_matches_single_part_loras():
    torch.manual_seed(0)
    base = Toy()
    hand, obj = _single(1), _single(2)
    for mm in (hand, obj):  # same base weights
        for (n, p), (n0, p0) in zip([(n, p) for n, p in mm.named_parameters() if "lora" not in n],
                                    base.named_parameters()):
            p.data.copy_(p0.data)
    g = Toy()
    g.load_state_dict(base.state_dict())
    GL.inject(g, 4, 4)
    GL.load_slot(g, L.lora_state_dict(hand), "hand")
    GL.load_slot(g, L.lora_state_dict(obj), "obj")
    x, t = torch.randn(4, 5, 8), torch.rand(4)
    GL.set_parts(g, X.pair_labels(2))
    y = g(x, t)
    yh, yo = hand(x, t), obj(x, t)
    assert torch.allclose(y[0::2], yh[0::2], atol=1e-5)
    assert torch.allclose(y[1::2], yo[1::2], atol=1e-5)
    # CFG-style doubled batch repeats the labels
    y2 = g(torch.cat([x, x]), torch.cat([t, t]))
    assert torch.allclose(y2[:4], y, atol=1e-5) and torch.allclose(y2[4:], y, atol=1e-5)
    # export round trip
    sd = GL.export_slot(g, "obj")
    assert set(sd) == set(L.lora_state_dict(obj))


def test_part_embedding_zero_init_and_effect():
    g = Toy()
    GL.inject(g, 4, 4)
    pe = GL.add_part_embedding(g)
    x, t = torch.randn(2, 5, 8), torch.rand(2)
    GL.set_parts(g, X.pair_labels(1))
    y0 = g(x, t)
    pe.inner.requires_grad_(False)
    with torch.no_grad():
        pe.pair_part_emb[OBJ] += 1.0
    y1 = g(x, t)
    assert torch.allclose(y0[0], y1[0]) and not torch.allclose(y0[1], y1[1])


def _geo(cx, cy, cz, L):
    """Axis-aligned crop: R = identity, a cube of side L (normalized) at distance r along +z (no rotation)."""
    return torch.eye(3), torch.tensor(float(np.linalg.norm([cx, cy, cz]))), torch.tensor(float(L))


def test_pair_grids_identity_samples_own_cells():
    R, r, L_ = _geo(0, 0, 1.0, 0.2)
    Rb, rb, Lb = torch.stack([R, R]), torch.stack([r, r]), torch.stack([L_, L_])
    grid, inside = X.pair_grids(Rb, rb, Lb)
    assert inside.all()
    # same cube: sampling the partner returns the partner's own token values exactly
    h = torch.randn(2, 16 ** 3, 6)
    other = h[[1, 0]].transpose(1, 2).reshape(2, 6, 16, 16, 16)
    s = torch.nn.functional.grid_sample(other, grid.view(2, -1, 1, 1, 3), align_corners=False).view(2, 6, -1)
    assert torch.allclose(s.transpose(1, 2), h[[1, 0]], atol=1e-3)  # float32 camera round trip


def test_pair_grids_disjoint_cubes_are_outside():
    R = torch.eye(3)
    # two cubes far apart in depth: r = 0.5 and r = 1.5, side 0.1 (normalized by r: L_n * r is metric side)
    Rb = torch.stack([R, R])
    grid, inside = X.pair_grids(Rb, torch.tensor([0.5, 1.5]), torch.tensor([0.1, 0.1]))
    assert not inside.any()


def test_exchange_zero_init_identity_and_gradients():
    torch.manual_seed(0)
    m = Toy(ch=16, nblocks=8)
    GL.inject(m, 4, 4)
    idx = X.install(m, every=4, rank=8)
    assert idx == [3, 7]

    def fwd(x, t, grid, gate):
        X.set_exchange(m, X.pair_labels(1), grid, gate)
        GL.set_parts(m, X.pair_labels(1))
        return m(x, t)

    x, t = torch.randn(2, 16 ** 3, 8), torch.rand(2)
    R, r, L_ = _geo(0, 0, 1.0, 0.2)
    grid, inside = X.pair_grids(torch.stack([R, R]), torch.stack([r, r]), torch.stack([L_, L_]))
    gate = X.pair_gate(inside, torch.tensor([True]))
    X.set_exchange(m, None, None, None, enabled=False)
    GL.set_parts(m, X.pair_labels(1))
    y_off = m(x, t)
    y_on = fwd(x, t, grid, gate)
    assert torch.allclose(y_on, y_off, atol=1e-6)  # zero-init up-projection: exact identity
    # after perturbing U, the hand output depends on the object sample's input
    with torch.no_grad():
        for mod in m.pair_exchange.values():
            for d in mod.dirs:
                d.up.weight.normal_(0, 0.1)
    x2 = x.clone()
    x2[1] += 1.0
    yh1, yh2 = fwd(x, t, grid, gate)[0], fwd(x2, t, grid, gate)[0]
    assert not torch.allclose(yh1, yh2)
    # gate 0 (CFG / dropout / no overlap) cuts the dependence again
    g0 = X.pair_gate(inside, torch.tensor([False]))
    assert torch.allclose(fwd(x, t, grid, g0)[0], fwd(x2, t, grid, g0)[0], atol=1e-6)
    # gradient reaches the exchange parameters and the amodal gate
    am = torch.rand(2, 16 ** 3, 3)
    X.set_exchange(m, X.pair_labels(1), grid, gate, am)
    m(x, t).square().mean().backward()
    d = m.pair_exchange["3"].dirs[HAND]
    assert d.up.weight.grad is not None and d.amodal_w.grad is not None and d.amodal_w.grad.abs().sum() > 0


def test_boxes_overlap_with_margin():
    bh = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=torch.float32)
    bo = torch.tensor([[10.4, 0, 20, 10], [30, 0, 40, 10]], dtype=torch.float32)
    ov = X.boxes_overlap(bh, bo, dilate=1.1)
    assert ov.tolist() == [True, False]
    assert X.boxes_overlap(bh[:1], bo[:1], dilate=1.0).tolist() == [False]


def test_amodal_token_channels():
    from sight_of_hand.pair import amodal as A
    H = W = 200
    K = np.array([[200.0, 0, 100], [0, 200.0, 100], [0, 0, 1]])
    z = np.zeros((H, W), bool)
    hm = z.copy(); hm[:, :100] = True
    masks = {"hand_amodal": hm, "hand_modal": hm, "obj_amodal": np.ones((H, W), bool), "obj_modal": ~hm}
    maps = A.channel_maps(masks, box=3)
    geo = {"R": np.eye(3), "r": 1.0, "L_n": 0.5}
    ch = A.token_channels(maps, K, geo)
    assert ch.shape == (16 ** 3, 3)
    p = A.cell_centres_np()
    left = p[:, 0] < -0.1  # grid x < 0 -> camera x < 0 -> u < 100: hand side, object hidden there
    assert ch[left, 0].mean() > 0.9 and ch[~left & (p[:, 0] > 0.1), 0].mean() < 0.1


def test_sdf_head_reads_block_output():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "pair"))
    import train_pair as TP

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_channels = 8
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(3)])

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return x

    m = Toy()
    TP.install_sdf_head(m, 1)
    x = torch.randn(4, 5, 8)
    m(x)
    ref = m.blocks[1](m.blocks[0](x))
    assert torch.allclose(m._sdf_feat, ref)
    labels = torch.tensor([0, 1, 0, 1])
    y = TP.sdf_predict(m, labels)
    assert y.shape == (4, 5)
    exp = m.pair_sdf_head.heads[1](ref[1]).squeeze(-1)
    assert torch.allclose(y[1], exp)
    y.sum().backward()
    assert all(p.grad is not None for p in m.pair_sdf_head.parameters())
    assert all("pair_" in n for n, _ in m.named_parameters() if "sdf" in n)


def test_sdf_head_bf16_features_without_autocast():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "pair"))
    import train_pair as TP

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_channels = 8
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(2)])

    m = Toy()
    TP.install_sdf_head(m, 1)
    m._sdf_feat = torch.randn(2, 5, 8).bfloat16()
    y = TP.sdf_predict(m, torch.tensor([0, 1]))
    assert y.dtype == torch.float32 and y.shape == (2, 5)


def test_contact_scores():
    import numpy as np
    from sight_of_hand.pair.contact import contact_mask, contact_scores
    rng = np.random.default_rng(0)
    G = np.c_[rng.uniform(0, 100, (4000, 2)), np.zeros(4000)]  # a plane, mm
    other = np.c_[rng.uniform(0, 20, (500, 2)), np.full(500, 3.0)]  # a patch 3 mm above one corner
    m = contact_mask(G, other)
    assert 0 < m.mean() < 0.2
    r = contact_scores(G + [0, 0, 0.5], G, m)
    assert r["contact/f@1"] > 0.95 and r["contact/err_mm"] < 1.0
    far = G.copy()
    far[m] += [0, 0, 4.0]  # contact region misplaced by 4 mm, the rest exact
    r = contact_scores(far, G, m)
    assert r["contact/recall@2"] < 0.25 and r["contact/f@5"] > 0.9
    assert np.isnan(contact_scores(G, G, np.zeros(len(G), bool))["contact/f@2"])
