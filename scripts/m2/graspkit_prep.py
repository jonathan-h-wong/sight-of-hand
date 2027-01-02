"""Prepare generated (TRELLIS) GLBs for GraspKit: real size, resting pose on a table, CoACD collision parts.

TRELLIS GLBs are Y-up and fit a unit cube. For each object this writes <out>/<name>/:
  collision.glb   convex parts (CoACD), metres, Z-up, resting on z=0, centred in xy
  visual.glb      the textured mesh in the same frame (main object only)
  meta.json       size_m, mass_kg, the 4x4 transform from the raw GLB to that pose, pose choice, part count

Only the main object is kept: the largest connected piece and pieces touching it. Runs on CPU.

  python scripts/m2/graspkit_prep.py --glb-dir glb/ --out prep/
"""

import argparse
import json
import multiprocessing
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import coacd
import numpy as np
import scipy.spatial
import trimesh
from shapely.geometry import Point, Polygon

from trellis_catalog import PILOT

# Rough real masses (kg) for the pilot objects; default 0.2 kg.
MASS = {
    "mug_white": 0.30, "mug_blue": 0.30, "can_soup": 0.35, "can_soda": 0.37, "box_cereal": 0.45,
    "box_cracker": 0.25, "bottle_soap": 0.50, "bottle_spray": 0.60, "bottle_ketchup": 0.45, "banana": 0.12,
    "apple": 0.15, "bowl_plastic": 0.15, "jar_jam": 0.40, "remote": 0.15, "drill": 1.30, "toothpaste": 0.12,
    "water_bottle": 0.50, "coffee_tin": 0.40, "sponge": 0.02, "pitcher": 0.40,
}
Y_UP_TO_Z_UP = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])


def upright_is_stable(mesh, tol=0.004, margin=0.1):
    """The generated (upright) pose is kept if the centre of mass lies over the base footprint, with a margin."""
    hull = mesh.convex_hull
    v = hull.vertices
    base = v[v[:, 2] < v[:, 2].min() + tol * mesh.extents.max()][:, :2]
    if len(base) < 3:
        return False
    try:
        poly = Polygon(base[scipy.spatial.ConvexHull(base).vertices])
    except Exception:
        return False
    com = mesh.center_mass if mesh.is_volume else hull.center_mass
    r = np.sqrt(poly.area / np.pi)
    return poly.buffer(-margin * r).contains(Point(com[:2]))


def rest_transform(mesh):
    """Keep the generated upright pose when it is statically stable, else the most probable resting pose."""
    if upright_is_stable(mesh):
        return np.eye(4), "upright", 1.0
    return stable_facet_pose(mesh)


def stable_facet_pose(mesh):
    """Rest on the largest convex-hull facet that holds the centre of mass (trimesh's compute_stable_poses hung
    for > 25 min on some boxes). Returns (T, "stable", facet area / hull area)."""
    from shapely.geometry import Point, Polygon
    hull = mesh.convex_hull
    com = mesh.center_mass if mesh.is_volume else mesh.centroid
    groups = [list(f) for f in hull.facets] + [[i] for i in set(range(len(hull.faces))) - set(np.concatenate(
        hull.facets).tolist() if len(hull.facets) else [])]
    best = None
    for g in groups:
        n = hull.face_normals[g[0]]
        area = float(hull.area_faces[g].sum())
        if best is not None and area <= best[1]:
            continue
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        pts = hull.vertices[np.unique(hull.faces[g])]
        poly = Polygon(np.c_[pts @ u, pts @ v]).convex_hull
        if poly.buffer(-1e-4).contains(Point(com @ u, com @ v)):
            best = (n, area)
    if best is None:  # no facet holds the COM (should not happen): largest facet
        g = max(groups, key=lambda g: hull.area_faces[g].sum())
        best = (hull.face_normals[g[0]], float(hull.area_faces[g].sum()))
    R = trimesh.geometry.align_vectors(best[0], [0, 0, -1.0])
    return R, "stable", best[1] / float(hull.area)


def main_object(mesh, gap=0.01, min_frac=0.002):
    """Keep the largest connected piece plus pieces within `gap` (unit-cube scale) of its surface, grown transitively
    (handles, caps, labels); drop separate objects that came from multi-object input images (the soap's brush, the
    drill's spare battery: a box-overlap rule kept that one, and it rode along welded to the drill).
    Connectivity is computed on an untextured copy with seam vertices merged; the textured mesh is masked by face."""
    g = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    g.merge_vertices(merge_tex=True, merge_norm=True)
    lab = trimesh.graph.connected_component_labels(g.face_adjacency, node_count=len(g.faces))
    n = lab.max() + 1
    if n <= 1:
        return mesh, 1.0
    area = np.bincount(lab, weights=g.area_faces, minlength=n)
    tri = g.triangles.reshape(-1, 9)
    lo = np.full((n, 3), np.inf); hi = np.full((n, 3), -np.inf)
    for k in range(3):
        np.minimum.at(lo, lab, tri[:, 3 * k:3 * k + 3]); np.maximum.at(hi, lab, tri[:, 3 * k:3 * k + 3])
    m = int(np.argmax(area))
    rng = np.random.default_rng(0)
    pts = []
    for c in range(n):  # surface samples per piece (face centroids, capped)
        f = np.nonzero(lab == c)[0]
        f = f if len(f) <= 4000 else rng.choice(f, 4000, replace=False)
        pts.append(g.triangles_center[f])
    ok = np.zeros(n, bool)
    ok[m] = True
    cand = set(np.nonzero(area >= min_frac * area.sum())[0]) - {m}
    frontier = [m]
    while frontier and cand:
        tree = scipy.spatial.cKDTree(np.concatenate([pts[c] for c in frontier]))
        frontier = []
        for c in sorted(cand):
            box_near = np.all(lo[c] <= hi[ok].max(0) + gap) and np.all(hi[c] >= lo[ok].min(0) - gap)
            if box_near and tree.query(pts[c], k=1, distance_upper_bound=gap)[0].min() <= gap:
                frontier.append(c)
        for c in frontier:
            ok[c] = True
            cand.discard(c)
    keep_faces = ok[lab]
    if keep_faces.all():
        return mesh, 1.0
    out = mesh.copy()
    out.update_faces(keep_faces)
    out.remove_unreferenced_vertices()
    return out, float(area[ok].sum() / area.sum())


def prep_one(glb, size_m, coacd_threshold, max_faces, max_parts, hull_tol=0.003):
    mesh = trimesh.load(glb, force="mesh")
    mesh, kept = main_object(mesh)
    mesh.apply_transform(Y_UP_TO_Z_UP)
    c = mesh.bounds.mean(0)
    s = size_m / float(mesh.extents.max())
    T0 = np.diag([s, s, s, 1.0]) @ trimesh.transformations.translation_matrix(-c)
    mesh.apply_transform(T0)
    simp = mesh.simplify_quadric_decimation(face_count=max_faces) if len(mesh.faces) > max_faces else mesh
    T1, pose, prob = rest_transform(simp)
    simp.apply_transform(T1)
    b = simp.bounds
    T2 = trimesh.transformations.translation_matrix([-(b[0, 0] + b[1, 0]) / 2, -(b[0, 1] + b[1, 1]) / 2, -b[0, 2]])
    simp.apply_transform(T2)
    # max_convex_hull: CoACD merges hulls down to the budget (dropping the smallest ones instead lost whole pieces:
    # a third of the banana bunch, the drill's battery, most of the bowl)
    # near-convex objects (boxes, cans, most bottles): the convex hull itself, when its surface hugs the visual
    # surface (99% of hull samples within hull_tol). CoACD took > 25 min on some boxes.
    hull = simp.convex_hull
    import igl
    Q = hull.sample(5000)
    dq = np.sqrt(igl.point_mesh_squared_distance(Q, np.asarray(simp.vertices), np.asarray(simp.faces))[0])
    if np.quantile(dq, 0.99) <= hull_tol:
        parts = [(np.asarray(hull.vertices), np.asarray(hull.faces))]
    else:
        parts = coacd.run_coacd(coacd.Mesh(simp.vertices, simp.faces), threshold=coacd_threshold, decimate=True,
                                max_convex_hull=max_parts)
    parts = [trimesh.Trimesh(v, f) for v, f in parts]
    parts = [p for p in parts if abs(p.volume) > 1e-10]
    T = T2 @ T1 @ T0 @ Y_UP_TO_Z_UP
    mesh.apply_transform(T2 @ T1)
    return parts, T, pose, prob, simp.extents, mesh, kept


def coverage(visual, parts, n=20000, seed=0):
    """Distance (m) from visual-surface samples to the union of the convex parts (0 inside one)."""
    import igl
    P = visual.sample(n, seed=seed) if "seed" in visual.sample.__code__.co_varnames else visual.sample(n)
    d = np.full(len(P), np.inf)
    for g in parts:
        h = g.convex_hull
        dd = np.sqrt(igl.point_mesh_squared_distance(P, np.asarray(h.vertices), np.asarray(h.faces))[0])
        dd[h.contains(P)] = 0.0
        d = np.minimum(d, dd)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--coacd-threshold", type=float, default=0.04)
    ap.add_argument("--max-faces", type=int, default=20000)
    ap.add_argument("--max-parts", type=int, default=64)
    ap.add_argument("--max-miss", type=float, default=0.01, help="reject an object if more than this fraction of its "
                    "visual surface is > 5 mm outside the collision parts")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--catalog", default="", help="trellis_assets.py objects parquet(s), comma-separated: objects with "
                    "status ok and their size_m (default: the pilot list)")
    ap.add_argument("--only", default="", help="prep just these names (comma-separated)")
    a = ap.parse_args()
    if a.catalog:
        import pandas as pd
        cat = pd.concat([pd.read_parquet(f) for f in a.catalog.split(",")])
        cat = cat[cat.status.isin(["ok", "multi_part"])] if "status" in cat else cat
        objs = list(zip(cat["name"], cat["size_m"].astype(float)))
    else:
        objs = [(name, size_m) for name, _g, _p, size_m in PILOT]
    if a.only:
        objs = [o for o in objs if o[0] in set(a.only.split(","))]
    jobs = [(a, name, size_m) for name, size_m in objs
            if os.path.exists(os.path.join(a.glb_dir, f"{name}.glb"))
            and not os.path.exists(os.path.join(a.out, name, "meta.json"))
            and not os.path.exists(os.path.join(a.out, name, "rejected.json"))]
    with multiprocessing.Pool(a.workers) as pool:
        for line in pool.imap_unordered(run_one, jobs):
            print(line, flush=True)


def run_one(job):
    a, name, size_m = job
    coacd.set_log_level("error")
    d = os.path.join(a.out, name)
    os.makedirs(d, exist_ok=True)
    parts, T, pose, prob, ext, visual, kept = prep_one(os.path.join(a.glb_dir, f"{name}.glb"), size_m,
                                                       a.coacd_threshold, a.max_faces, a.max_parts)
    cov = coverage(visual, parts)
    miss5, miss_max = float((cov > 0.005).mean()), float(cov.max())
    if miss5 > a.max_miss:
        json.dump({"name": name, "rejected": "collision coverage", "miss5": miss5, "miss_max_m": miss_max},
                  open(os.path.join(d, "rejected.json"), "w"))
        return f"{name:16s} REJECTED collision misses {100 * miss5:.1f}% of the surface by > 5 mm (max {1e3 * miss_max:.0f} mm)"
    trimesh.Scene({f"part_{i}": p for i, p in enumerate(parts)}).export(os.path.join(d, "collision.glb"))
    visual.export(os.path.join(d, "visual.glb"))  # textured main object, already in the resting pose
    # mass: the pilot's table, else a light-household density (400 kg/m^3) on the collision volume
    vol = float(sum(abs(p.volume) for p in parts))
    mass = MASS.get(name, float(np.clip(400.0 * vol, 0.03, 1.5)))
    meta = dict(name=name, size_m=size_m, mass_kg=round(mass, 3), volume_m3=vol, transform=T.tolist(), pose=pose,
                pose_prob=prob, extents_m=ext.round(4).tolist(), n_parts=len(parts), kept_area_frac=kept,
                coll_miss5_frac=miss5, coll_miss_max_m=miss_max)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    return f"{name:16s} {pose:7s} p={prob:.2f} ext={np.round(ext, 3)} parts={len(parts)} kept={kept:.3f} miss5={100 * miss5:.1f}%"


if __name__ == "__main__":
    main()
