"""Joint-flow geometry and hand-state tests (CPU). MANO tests need MANO_DIR (the mano_v1_2/models directory)."""
import os

import numpy as np
import pytest
import torch

from sight_of_hand.b0 import crop as C
from sight_of_hand.joint import boxcrop as BC
from sight_of_hand.joint import exchange as X

MANO_DIR = os.environ.get("MANO_DIR", "")
K = np.array([[615.0, 0, 320], [0, 615.0, 240], [0, 0, 1]])


def test_box_crop_frames_the_box():
    geo = BC.box_crop((300, 200, 380, 290), K, 0.7, 1.5, 512)
    centre = np.linalg.inv(K) @ [340, 245, 1]
    assert np.allclose(C.project(centre[None], geo), [[256, 256]], atol=1e-6)
    uv = C.project(np.array([[300, 200, 1], [380, 290, 1.0]]) @ np.linalg.inv(K).T, geo)
    half = 256 / 1.5
    assert np.abs(uv - 256).max() <= half + 1e-6 and np.isclose(np.abs(uv - 256).max(), half)


def test_grid_to_cam_port_matches_numpy():
    geo = BC.box_crop((100, 120, 220, 260), K, 0.55, 1.5, 512)
    g = np.random.default_rng(0).random((64, 3)) - 0.5
    ref = C.grid_to_cam(g, geo)
    args = (torch.tensor(geo["R"])[None], torch.tensor([geo["r"]]), torch.tensor([geo["L_n"]]))
    got = X.grid_to_cam(torch.tensor(g)[None], *args)[0].numpy()
    assert np.abs(ref - got).max() < 1e-6  # metres; r and L_n are float32 here
    back = X.cam_to_grid(torch.tensor(ref)[None], *args)[0].numpy()
    assert np.abs(back - g).max() < 1e-6


def test_token_centres_follow_projgrid_order():
    R = torch.eye(3, dtype=torch.float64)[None]
    tc = X.token_centres(R, torch.tensor([1.0], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))
    g = X.cam_to_grid(tc, R, torch.tensor([1.0], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))[0]
    ax = torch.linspace(-0.5, 0.5, 16, dtype=torch.float64)
    assert torch.allclose(g[1], torch.stack([ax[0], ax[0], ax[1]]))   # z fastest
    assert torch.allclose(g[16], torch.stack([ax[0], ax[1], ax[0]]))
    assert torch.allclose(g[256], torch.stack([ax[1], ax[0], ax[0]]))  # x slowest


def test_jitter_empirical_reproduces_errors():
    err = {"dx": [0.1], "dy": [-0.05], "logscale": [np.log(1.2)]}
    b = BC.jitter_box_empirical((100, 100, 200, 300), np.random.default_rng(0), err)
    assert np.allclose(b, (100, 70, 220, 310))  # centre (160, 190), side x1.2


@pytest.mark.skipif(not os.path.isdir(MANO_DIR), reason="MANO_DIR not set")
def test_state_roundtrip_right_and_mirrored_left():
    from sight_of_hand.joint import hand as H
    torch.manual_seed(0)
    mano = {s: H.ManoR(MANO_DIR, s) for s in ("right", "left")}
    B = 4
    pm = torch.cat([torch.randn(B, 3), torch.randn(B, 45) * 0.5, torch.randn(B, 3) * 0.05 + torch.tensor([0, 0, 0.6])], 1)
    be = torch.zeros(B, 10)  # beta = 0: left = mirrored right exactly (MANO's left shapedirs are unmirrored)
    left = torch.tensor([False, False, True, True])
    Rh = torch.stack([torch.tensor(C.look_at(np.r_[np.random.randn(2) * 0.2, 1.0]), dtype=torch.float32) for _ in range(B)])
    Mm = torch.diag(torch.tensor([-1.0, 1, 1]))
    Rs, wr, vc = torch.zeros(B, 16, 3, 3), torch.zeros(B, 3), torch.zeros(B, 778, 3)
    for s in ("right", "left"):
        sel = (left if s == "left" else ~left).nonzero()[:, 0]
        v, j = mano[s](pm[sel, :3], pm[sel, 3:48], be[sel], pm[sel, 48:51])
        Rs[sel], wr[sel], vc[sel] = mano[s].pca_to_rotmats(pm[sel, :3], pm[sel, 3:48]), j[:, 0], v
    r_h = vc.mean(1).norm(dim=-1)
    S = torch.where(left.view(B, 1, 1), Mm.expand(B, 3, 3), torch.eye(3).expand(B, 3, 3))
    R16 = torch.cat([(S @ Rh @ Rs[:, 0] @ S)[:, None], S[:, None] @ Rs[:, 1:] @ S[:, None]], 1)
    st = H.params_to_state(R16, be, torch.einsum("bij,bj->bi", S @ Rh, wr), r_h)
    vs, _ = H.state_to_mesh(st, mano["right"], r_h)
    assert (H.crop_to_camera(vs, Rh, left) - vc).norm(dim=-1).max() < 1e-5


@pytest.mark.skipif(not os.path.isdir(MANO_DIR), reason="MANO_DIR not set")
def test_hand_features_sign_and_zero_init_head():
    from sight_of_hand.joint import hand as H
    mano = H.ManoR(MANO_DIR, "right")
    v = mano.v_template[None]
    n = X.vertex_normals(v, torch.as_tensor(mano.faces))
    hf_out = X.hand_token_features(v, n, X.mano_part_onehot(mano.weights), mano.v_template, v + 0.004 * n)
    hf_in = X.hand_token_features(v, n, X.mano_part_onehot(mano.weights), mano.v_template, v - 0.004 * n)
    assert (hf_out[..., 0] > 0).float().mean() > 0.99 and (hf_in[..., 0] < 0).float().mean() > 0.99
    far = X.hand_token_features(v, n, X.mano_part_onehot(mano.weights), mano.v_template, v + 0.2)
    assert (far[..., 0] > 0).all()
