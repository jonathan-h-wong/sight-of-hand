"""C1 per-part perspective crop (hand or object), on top of the B0 geometry (sight_of_hand.b0.geometry).

The B0 cube is the padded frame's extent at the wrist plane (~0.9 m at DexYCB depths, 28 mm per 32^3 cell). C1
puts one cube around one part instead:

  centre   c = centre of the part's camera-frame axis-aligned bounding box (oracle, from the GT mesh)
  camera   a virtual camera at the same optical centre, rotated to look at c (look-at with the camera's y axis
           kept "down"): q = R p. The part centre lands on the optical axis at distance r = |c|.
  norm     q_n = q / r, so the cube's mid-plane passes through the part centre at D_n = 1 (B0's rule with the
           part-centre distance in place of the wrist depth).
  cube     side L_n = 2 * pad * max_i ||q_n,i - (0, 0, 1)||_inf: the padded bounding cube of the part around its
           centre, so the part is always contained (|g| <= 0.5 / pad).
  image    the frame resampled into that virtual camera at N x N pixels with fx' = fy' = N / L_n and the principal
           point at the centre: pixel_crop ~ K' R K^-1 pixel_frame. Then camera_angle_x = 2 atan(L_n / 2) and the
           cube's mid-plane spans the crop exactly: the stock camera rule (D_n = 1, mesh_scale = 1 / L_n) holds
           unchanged, so every downstream B0 tool (encode, train, ProjGrid) runs as is in the rotated frame.
Grid <-> camera: g = cam_to_grid(R p, r, L_n);  p = R^T grid_to_cam(g, r, L_n).
"""
import math

import numpy as np

from sight_of_hand.b0 import geometry as G


def look_at(c):
    """Rotation R (rows = the virtual camera's x, y, z axes in the original camera frame) with R c on +z."""
    z = np.asarray(c, np.float64) / np.linalg.norm(c)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def part_crop(V, pad=1.1, N=512):
    """Crop geometry of one part from its camera-frame vertices V (n, 3), metres."""
    V = np.asarray(V, np.float64)
    c = (V.min(0) + V.max(0)) / 2
    R = look_at(c)
    r = float(np.linalg.norm(c))
    qn = V @ R.T / r
    L = float(2 * pad * np.abs(qn - [0.0, 0.0, 1.0]).max())
    f = N / L
    return {"R": R, "r": r, "L_n": L, "camera_angle_x": 2.0 * math.atan(L / 2.0), "mesh_scale": 1.0 / L,
            "N": int(N), "K_crop": np.array([[f, 0, N / 2], [0, f, N / 2], [0, 0, 1.0]]), "centre": c, "pad": pad,
            "side_mm": L * r * 1000.0}


def homography(K, geo):
    """3x3 map from original-frame pixels to crop pixels (pixel-centre convention on both sides)."""
    return geo["K_crop"] @ geo["R"] @ np.linalg.inv(K)


def crop_image(img, K, geo, order=1):
    """Resample img (H, W[, C]) into the crop camera (N x N). Pixels from outside the frame are 0.
    Pixel centres at integer coordinates (OpenCV convention, as K); bilinear (order=1) or nearest (order=0)."""
    from scipy.ndimage import map_coordinates
    N = geo["N"]
    Hinv = np.linalg.inv(homography(K, geo))
    v, u = np.mgrid[0:N, 0:N].astype(np.float64)
    src = np.stack([u.ravel(), v.ravel(), np.ones(N * N)])
    s = Hinv @ src
    su, sv = s[0] / s[2], s[1] / s[2]
    img = np.asarray(img)
    chans = img[..., None] if img.ndim == 2 else img
    out = np.stack([map_coordinates(chans[..., k].astype(np.float32), [sv, su], order=order, mode="constant", cval=0.0)
                    for k in range(chans.shape[-1])], -1).reshape(N, N, -1)
    out = np.clip(np.rint(out), 0, 255).astype(img.dtype) if img.dtype == np.uint8 else out.astype(img.dtype)
    return out[..., 0] if img.ndim == 2 else out


def cam_to_grid(p, geo):
    return G.cam_to_grid(np.asarray(p, np.float64) @ geo["R"].T, geo["r"], geo["L_n"])


def grid_to_cam(g, geo):
    return G.grid_to_cam(g, geo["r"], geo["L_n"]) @ geo["R"]


def project(p, geo):
    """Camera-frame points -> crop pixels."""
    q = np.asarray(p, np.float64) @ geo["R"].T
    uv = q @ geo["K_crop"].T
    return uv[:, :2] / uv[:, 2:3]


def to_record(geo):
    """Flat, JSON/parquet-friendly crop record (R row-major)."""
    return {"crop_r": geo["r"], "crop_L_n": geo["L_n"], "crop_camera_angle_x": geo["camera_angle_x"],
            "crop_N": geo["N"], "crop_pad": geo["pad"], "crop_side_mm": geo["side_mm"],
            **{f"crop_R{i}{j}": float(geo["R"][i, j]) for i in range(3) for j in range(3)},
            **{f"crop_c{k}": float(geo["centre"][k]) for k in range(3)}}


def from_record(rec):
    R = np.array([[rec[f"crop_R{i}{j}"] for j in range(3)] for i in range(3)], np.float64)
    L, N = float(rec["crop_L_n"]), int(rec["crop_N"])
    f = N / L
    return {"R": R, "r": float(rec["crop_r"]), "L_n": L, "camera_angle_x": float(rec["crop_camera_angle_x"]),
            "mesh_scale": 1.0 / L, "N": N, "K_crop": np.array([[f, 0, N / 2], [0, f, N / 2], [0, 0, 1.0]]),
            "centre": np.array([rec[f"crop_c{k}"] for k in range(3)]), "pad": float(rec["crop_pad"]),
            "side_mm": float(rec["crop_side_mm"])}
