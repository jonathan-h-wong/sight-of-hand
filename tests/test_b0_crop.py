"""C1 per-part crop (sight_of_hand.b0.crop) against Pixal3D's ProjGrid projection and the original pinhole camera.

    PIXAL3D_DIR=/path/to/Pixal3D python -m pytest tests/test_b0_crop.py -q
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0 import geometry as G  # noqa: E402
from test_b0_geometry import K, px  # noqa: E402,F401


def _part(rng, centre, size=0.09, n=500):
    return np.asarray(centre) + rng.uniform(-size, size, (n, 3))


@pytest.mark.parametrize("centre", [(0.0, 0.0, 0.8), (0.18, -0.12, 0.7), (-0.25, 0.15, 1.0)])
def test_crop_contains_and_roundtrips(centre):
    rng = np.random.default_rng(0)
    V = _part(rng, centre)
    geo = C.part_crop(V, pad=1.1, N=512)
    assert np.allclose(geo["R"] @ geo["R"].T, np.eye(3)) and abs(np.linalg.det(geo["R"]) - 1) < 1e-9
    assert np.allclose(geo["R"] @ geo["centre"], [0, 0, geo["r"]])   # part centre on the virtual optical axis
    g = C.cam_to_grid(V, geo)
    assert G.contained(g) and np.abs(g).max() == pytest.approx(0.5 / 1.1)
    assert np.allclose(C.grid_to_cam(g, geo), V)
    assert np.allclose(C.from_record(C.to_record(geo))["K_crop"], geo["K_crop"])


def test_camera_rule_holds_in_the_crop():
    geo = C.part_crop(_part(np.random.default_rng(1), (0.1, 0.05, 0.85)))
    assert G.cube_side(geo["camera_angle_x"]) == pytest.approx(geo["L_n"])
    assert G.camera_angle_x(geo["N"], geo["K_crop"][0, 0]) == pytest.approx(geo["camera_angle_x"])


def test_homography_matches_pinhole():
    """A point projected by the original camera then warped lands where the crop camera projects it."""
    rng = np.random.default_rng(2)
    V = _part(rng, (0.2, -0.1, 0.75))
    geo = C.part_crop(V)
    uv0 = (V @ K.T)[:, :2] / V[:, 2:3]
    h = C.homography(K, geo) @ np.c_[uv0, np.ones(len(uv0))].T
    assert np.abs((h[:2] / h[2]).T - C.project(V, geo)).max() < 1e-6


def test_crop_image_resamples_frame():
    """A bright pixel in the frame shows up at its homography location in the crop."""
    geo = C.part_crop(_part(np.random.default_rng(3), (0.15, 0.1, 0.8)))
    p = geo["centre"] + [0.02, -0.03, 0.0]
    u, v = np.rint((K @ p)[:2] / p[2]).astype(int)
    img = np.zeros((480, 640), np.uint8)
    img[v - 2:v + 3, u - 2:u + 3] = 255
    out = C.crop_image(img, K, geo)
    h = C.homography(K, geo) @ [u, v, 1.0]
    cu, cv = h[:2] / h[2]
    yy, xx = np.nonzero(out > 128)
    assert abs(xx.mean() - cu) < 1.0 and abs(yy.mean() - cv) < 1.0


def test_projgrid_matches_crop_camera(px):  # noqa: F811
    """Part points through the crop grid frame and ProjGrid's stock front camera land on the crop-camera pixel."""
    rng = np.random.default_rng(4)
    V = _part(rng, (-0.2, 0.1, 0.9))
    geo = C.part_crop(V, N=512)
    g = C.cam_to_grid(V, geo)
    w = torch.tensor(2 * g @ G.R_PROJ.T, dtype=torch.float32) / geo["mesh_scale"] / 2
    T = torch.tensor(G.front_transform_matrix(1.0))[None]
    res = 518
    uv = px["project_points_to_image_batch"](w[None], T, torch.tensor([geo["camera_angle_x"]]), res)[0][0].numpy()
    pin = (C.project(V, geo) + 0.5) * res / geo["N"] - 0.5
    assert np.abs(uv - pin).max() < 1.0, np.abs(uv - pin).max()


@pytest.mark.parametrize("centre", [(0.0, 0.0, 0.8), (0.2, -0.12, 0.7), (-0.3, 0.18, 1.0)])
def test_offaxis_pose_projects_into_the_original_frame(px, centre):  # noqa: F811
    """C1 cube points through ProjGrid with the off-axis pose (sight_of_hand.b0.offaxis.c2w) and the padded frame's
    camera_angle_x land on the real pinhole pixel of the padded frame."""
    from sight_of_hand.b0 import offaxis as O
    rng = np.random.default_rng(5)
    V = _part(rng, centre)
    geo = C.part_crop(V)
    g = C.cam_to_grid(V, geo)
    H_, W_ = 480, 640
    S, ox, oy = G.pad_params(K, H_, W_)
    cax = G.camera_angle_x(S, K[0, 0])
    w = torch.tensor(2 * g @ G.R_PROJ.T, dtype=torch.float32) / geo["mesh_scale"] / 2
    T = torch.tensor(O.c2w(geo["R"]), dtype=torch.float32)[None]
    res = 518
    uv = px["project_points_to_image_batch"](w[None], T, torch.tensor([cax]), res)[0][0].numpy()
    pin = (V @ K.T)[:, :2] / V[:, 2:3] + [ox, oy]
    pin = (pin + 0.5) * res / S - 0.5
    assert np.abs(uv - pin).max() < 1.0 * res / S + 1e-3, np.abs(uv - pin).max()


def test_offaxis_identity_is_front_camera():
    from sight_of_hand.b0 import offaxis as O
    assert np.allclose(O.c2w(np.eye(3)), G.front_transform_matrix(1.0))
