"""Signed distance of token centres to a part's GT surface (deep supervision targets and the linear probe).

Sign from the nearest surface sample's face normal (+ outside): MANO is open at the wrist, so no inside test.
"""
import numpy as np

CLIP_MM = 30.0


def signed_dist(q, V, F, n=60000, seed=5):
    """Signed distance (m) of points q (N,3) to the mesh (V, F)."""
    import trimesh
    from scipy.spatial import cKDTree
    m = trimesh.Trimesh(V, F, process=False)
    pts, fi = trimesh.sample.sample_surface(m, n, seed=seed)
    d, j = cKDTree(pts).query(q)
    s = np.sign(((q - pts[j]) * m.face_normals[fi[j]]).sum(1))
    s[s == 0] = 1
    return d * s


def token_partner_sdf(geos, meshes, cc, clip=CLIP_MM):
    """geos {hand, obj} crop records, meshes {hand: (V, F), obj: (V, F)} camera metres, cc (4096,3) token centres in
    the crop grid (exchange.cell_centres) -> {hand: hand tokens' distance (mm) to the object, obj: object tokens'
    distance to the hand}, clipped to +-clip."""
    from sight_of_hand.b0 import crop as C
    out = {}
    for p, q in (("hand", "obj"), ("obj", "hand")):
        pc = C.grid_to_cam(cc, geos[p])
        out[p] = np.clip(signed_dist(pc, *meshes[q]) * 1000, -clip, clip)
    return out
