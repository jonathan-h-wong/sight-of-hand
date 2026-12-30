"""Shared geometry for the novel-view test-time augmentation test (scripts/mv/nvs_views.py, nvs_recon.py).

Camera A's look-at crop defines a Pixal3D world (mv_depth_test.c2w): cube centre at the origin, camera A at
(0, -1, 0) looking along +y with image up = world +z, unit = the crop distance r_A. Orbit views rotate camera A's
camera-to-world about the cube centre: azimuth about world z (image up), elevation about world x (image right), same
intrinsics. Points in camera A's metric frame map to the world by X = WM (R_A p / r_A) + (0, -1, 0).
"""
import math

import numpy as np
from PIL import Image

WM = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
FLIP = np.array([1.0, -1.0, -1.0])  # Blender camera axes <-> OpenCV camera axes

# 8 views inside +-10 deg: the 4 axis directions at 5 and at 10 deg (az, el)
OFFSETS = [(5, 0), (-5, 0), (0, 5), (0, -5), (10, 0), (-10, 0), (0, 10), (0, -10)]


def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def orbit_c2w(TA, az, el):
    """Blender c2w of camera A rotated about the cube centre (world origin) by az (about z) then el (about the
    rotated camera's right axis)."""
    Rz = rot("z", az)
    right = Rz @ TA[:3, :3] @ np.array([1.0, 0, 0])
    k = right / np.linalg.norm(right)
    a = math.radians(el)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Re = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    M = Re @ Rz
    T = np.eye(4)
    T[:3, :3] = M @ TA[:3, :3]
    T[:3, 3] = M @ TA[:3, 3]
    return T


def a_to_world(P, gA):
    return (P @ gA["R"].T / gA["r"]) @ WM.T + np.array([0.0, -1.0, 0.0])


def project(P, gA, T, cax, N):
    """Camera-A-frame points (metres) -> pixel (u, v) and OpenCV depth (world units) in the view with Blender c2w T,
    horizontal fov cax, N x N crop."""
    X = a_to_world(P, gA)
    cam = (X - T[:3, 3]) @ T[:3, :3] * FLIP
    f = N / 2 / math.tan(cax / 2)
    z = cam[:, 2]
    uv = cam[:, :2] / z[:, None] * f + N / 2
    return uv, z


def splat_mask(uv, N, rad=2):
    """Binary N x N mask of projected points, dilated by rad px (dense surface samples -> filled silhouette)."""
    import cv2
    m = np.zeros((N, N), np.uint8)
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < N) & (v >= 0) & (v < N)
    m[v[ok], u[ok]] = 1
    if rad:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return m.astype(bool)


def zmap(uv, z, N, part=None):
    """Per-pixel nearest depth (and part id) of projected points; inf where empty."""
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < N) & (v >= 0) & (v < N) & (z > 0)
    zz = np.full(N * N, np.inf)
    i = v[ok] * N + u[ok]
    o = np.argsort(-z[ok])
    zz[i[o]] = z[ok][o]
    if part is None:
        return zz.reshape(N, N)
    pt = np.zeros(N * N, np.int8)
    pt[i[o]] = part[ok][o]
    return zz.reshape(N, N), pt.reshape(N, N)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def on_white(rgba):
    """RGBA (PIL or array) -> RGB array composited on white."""
    x = np.asarray(rgba).astype(np.float32)
    al = x[..., 3:4] / 255.0
    return (x[..., :3] * al + 255.0 * (1 - al)).astype(np.uint8)


def white_mask(rgb, thr=28, min_area=200):
    """Foreground of a view generated on a white background: pixels far from white, cleaned (largest components,
    holes filled)."""
    import cv2
    x = np.asarray(rgb).astype(np.int16)
    m = ((255 - x).max(-1) > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 1
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ff = np.pad(keep, 1).copy()  # fill holes (white object parts enclosed by foreground): flood the background
    cv2.floodFill(ff, None, (0, 0), 2)
    keep = (ff[1:-1, 1:-1] != 2).astype(np.uint8)
    return keep.astype(bool)


def to_rgba(rgb, mask):
    return Image.fromarray(np.concatenate([np.asarray(rgb)[..., :3], (mask * 255).astype(np.uint8)[..., None]], -1))


def part_rgba(view_rgba, lab_crop, part):
    """The fused matte restricted to one part (1 hand, 2 object): the single-part input of the separate runs."""
    x = np.asarray(view_rgba).copy()
    x[..., 3] = np.where(lab_crop == part, x[..., 3], 0)
    return Image.fromarray(x)
