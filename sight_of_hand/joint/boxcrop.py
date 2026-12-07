"""Box-driven part crops (joint flow spec, "Inputs, crops and frames"): the C1 virtual camera, built from a 2D box.

C1 (sight_of_hand.b0.crop.part_crop) frames a part from its GT 3D vertices. Here the frame comes from a 2D box, as
at test time (INSID3 -> prompted amodal head v2 -> box at probability 0.3 -> 1.5x pad):

  axis     the ray through the box centre: R = look_at(K^-1 [cx, cy, 1]) (rows = the virtual camera's axes)
  extent   the box's 4 corners, rotated into the virtual camera, give normalized half-extents a = max |x/z|, |y/z|;
           the cube side is L_n = 2 * pad * a (pad scales the box side, as amodal_from_insid3.pad_box)
  depth    r = the distance used for D_n = 1 normalization: the GT part centre's distance (oracle depth, v1), so the
           cube is centred at r along the box ray
Everything else is part_crop's record (same keys), so encode_b0 / eval_crop / ProjGrid run unchanged.

Train-time jitter (spec: training crops from GT-mask boxes with jitter, so the framing matches the deployed boxes):
jitter_box() moves the centre by a normal offset in units of the box size and rescales the side log-normally.
"""
import math

import numpy as np

from sight_of_hand.b0 import crop as C


def box_crop(box, K, r, pad=1.5, N=512):
    """box (x0, y0, x1, y1) in frame pixels (pixel-centre convention as K), K (3,3), r (m) -> crop geometry dict."""
    x0, y0, x1, y1 = map(float, box)
    Kinv = np.linalg.inv(np.asarray(K, np.float64))
    ray = Kinv @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
    R = C.look_at(ray)
    corners = np.array([[x0, y0, 1.0], [x1, y0, 1.0], [x0, y1, 1.0], [x1, y1, 1.0]]) @ Kinv.T @ R.T
    a = float(np.abs(corners[:, :2] / corners[:, 2:3]).max())
    L = 2.0 * pad * a
    f = N / L
    centre = r * ray / np.linalg.norm(ray)
    return {"R": R, "r": float(r), "L_n": L, "camera_angle_x": 2.0 * math.atan(L / 2.0), "mesh_scale": 1.0 / L,
            "N": int(N), "K_crop": np.array([[f, 0, N / 2], [0, f, N / 2], [0, 0, 1.0]]), "centre": centre,
            "pad": float(pad), "side_mm": L * r * 1000.0}


def part_distance(V):
    """The oracle depth: distance of the part's camera-frame bounding-box centre (C1's r)."""
    V = np.asarray(V, np.float64)
    return float(np.linalg.norm((V.min(0) + V.max(0)) / 2))


def jitter_box(box, rng, sd_centre=0.0, sd_logscale=0.0, W=640, H=480):
    """Gaussian centre shift (sd in units of the box side, per axis) and log-normal side scale, clipped to stay a box
    that touches the frame."""
    x0, y0, x1, y1 = map(float, box)
    w, h = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2 + rng.normal(0, sd_centre) * w
    cy = (y0 + y1) / 2 + rng.normal(0, sd_centre) * h
    s = math.exp(rng.normal(0, sd_logscale))
    w, h = w * s, h * s
    cx, cy = min(max(cx, 0.0), W), min(max(cy, 0.0), H)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def jitter_box_empirical(box, rng, err, W=640, H=480):
    """Resample one (dx, dy, log side scale) triple from measured box errors err = {"dx", "dy", "logscale"} (lists,
    box_error_stats on held-out frames) and apply it to a GT box: the train framing then follows the deployed boxes'
    error distribution, heavy tails included."""
    i = int(rng.integers(len(err["dx"])))
    x0, y0, x1, y1 = map(float, box)
    w, h = x1 - x0, y1 - y0
    cx = min(max((x0 + x1) / 2 + err["dx"][i] * w, 0.0), W)
    cy = min(max((y0 + y1) / 2 + err["dy"][i] * h, 0.0), H)
    s = math.exp(err["logscale"][i])
    return (cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2)


def box_error_stats(pred, gt):
    """Centre offset (per axis, in units of the GT box side) and log side ratio of predicted vs GT boxes; arrays of
    (x0, y0, x1, y1). -> dict of the sds jitter_box takes, plus the raw arrays."""
    p, g = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    gw, gh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]
    dx = ((p[:, 0] + p[:, 2]) - (g[:, 0] + g[:, 2])) / 2 / gw
    dy = ((p[:, 1] + p[:, 3]) - (g[:, 1] + g[:, 3])) / 2 / gh
    ls = 0.5 * (np.log((p[:, 2] - p[:, 0]) / gw) + np.log((p[:, 3] - p[:, 1]) / gh))
    return {"sd_centre": float(np.sqrt(np.mean(np.r_[dx, dy] ** 2))), "sd_logscale": float(ls.std()),
            "mean_logscale": float(ls.mean()), "dx": dx, "dy": dy, "logscale": ls}
