"""CPU ray-traced scenes for the M2 synthetic set (Embree through trimesh + embreex; no GL, no Blender).

ForeHOI ships scene data (GraspXL MANO + object poses, the object mesh without texture) and fixed close-up renders, but
no renderer or materials. Every ForeHOI object is an Objaverse object whose textured GLB matches object_mesh.obj after a
recentre and an isotropic scale (identity rotation; checked by chamfer), so scenes are rebuilt here from the scene data:

  hand      MANO (GraspXL pose), procedural skin albedo, smooth normals
  forearm   elliptical frustum from MANO's wrist opening (fitted to the open boundary loop) away from the fingers,
            then an upper arm bending upward; same skin, optional sleeve; it also hides MANO's open wrist
  object    the Objaverse GLB (base-colour texture, vertex colours or factor), aligned to object_mesh.obj
  others    distractor objects (other Objaverse GLBs at their GraspXL scale) standing on the table
  table     a finite plane under the scene (GraspXL world is z-up), tiled texture
  world     rays that miss everything read the HDRI panorama (z-up equirect); the sun is the HDRI's brightest
            region, ambient its mean; one shadow ray per hit; 2x2 supersampling

Images are linear-light shaded and gamma encoded; textures are treated as sRGB. Masks come from
sight_of_hand.amodal.raycast (pixel centres) on the same geometry, so they agree with the RGB.
"""
import numpy as np

SKIN = np.array([(233, 196, 170), (225, 184, 153), (214, 168, 140), (198, 145, 115), (180, 125, 95), (160, 108, 80),
                 (132, 88, 64), (105, 70, 50), (82, 55, 40), (222, 176, 150)], np.float32) / 255.0  # sRGB albedo


def srgb_to_lin(c):
    return np.power(np.clip(c, 0, 1), 2.2)


def lin_to_srgb(c):
    return np.power(np.clip(c, 0, 1), 1 / 2.2)


# --------------------------------------------------------------------------------------------------- appearance
class Part:
    """A mesh (world frame) with an albedo. kind: 'tex' (uv + image, repeat wrap), 'vcol' (per-vertex), 'const'."""

    def __init__(self, V, F, name, kind="const", color=(0.6, 0.6, 0.6), uv=None, image=None, vcol=None, spec=0.04,
                 smooth=True):
        import trimesh
        self.V, self.F, self.name, self.kind = np.asarray(V, np.float64), np.asarray(F, np.int64), name, kind
        self.color = srgb_to_lin(np.asarray(color, np.float32))
        self.uv, self.vcol, self.spec = uv, None if vcol is None else srgb_to_lin(np.asarray(vcol, np.float32)), spec
        self.image = None if image is None else srgb_to_lin(np.asarray(image, np.float32))
        m = trimesh.Trimesh(self.V, self.F, process=False)
        self.vn = np.asarray(m.vertex_normals, np.float64) if smooth else None
        self.fn = np.asarray(m.face_normals, np.float64)

    def albedo(self, tri, bary):
        if self.kind == "tex" and self.uv is not None and self.image is not None:
            uv = np.einsum("nk,nkc->nc", bary, self.uv[self.F[tri]])
            h, w = self.image.shape[:2]
            x = (uv[:, 0] % 1.0) * (w - 1)
            y = (1 - uv[:, 1] % 1.0) * (h - 1)
            x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
            x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            im = self.image
            c = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x1] * fx * (1 - fy) + im[y1, x0] * (1 - fx) * fy
                 + im[y1, x1] * fx * fy)
            return c[:, :3] * self.color
        if self.kind == "vcol" and self.vcol is not None:
            return np.einsum("nk,nkc->nc", bary, self.vcol[self.F[tri]])[:, :3]
        return np.broadcast_to(self.color[:3], (len(tri), 3)).copy()

    def normal(self, tri, bary):
        if self.vn is None:
            return self.fn[tri]
        n = np.einsum("nk,nkc->nc", bary, self.vn[self.F[tri]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def load_glb(data):
    """Objaverse GLB bytes -> list of (V, F, kind, kwargs) in the GLB frame (scene graph transforms applied)."""
    import io
    import trimesh
    s = trimesh.load(io.BytesIO(data), file_type="glb", force="scene")
    out = []
    for name, (g, T) in _scene_meshes(s):
        V = trimesh.transform_points(np.asarray(g.vertices, np.float64), T)
        F = np.asarray(g.faces, np.int64)
        if len(F) == 0:
            continue
        vis, kw = g.visual, {}
        kind = "const"
        try:
            if isinstance(vis, trimesh.visual.texture.TextureVisuals):
                mat = vis.material
                img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
                fac = getattr(mat, "baseColorFactor", None)
                if fac is None:
                    fac = getattr(mat, "diffuse", None)
                col = (np.asarray(fac, np.float32)[:3] / (255.0 if np.asarray(fac).max() > 1 else 1.0)
                       if fac is not None else np.ones(3, np.float32))
                if img is not None and vis.uv is not None and len(vis.uv) == len(V):
                    im = np.asarray(img.convert("RGB"), np.float32) / 255.0
                    if max(im.shape[:2]) > 1024:  # keep memory bounded; 1K is plenty at 60-150 px on screen
                        import cv2
                        s_ = 1024 / max(im.shape[:2])
                        im = cv2.resize(im, (int(im.shape[1] * s_), int(im.shape[0] * s_)), interpolation=cv2.INTER_AREA)
                    kind, kw = "tex", {"uv": np.asarray(vis.uv, np.float64), "image": im, "color": col}
                else:
                    kw = {"color": col}
            elif isinstance(vis, trimesh.visual.color.ColorVisuals) and vis.kind == "vertex":
                kind, kw = "vcol", {"vcol": np.asarray(vis.vertex_colors, np.float32)[:, :3] / 255.0}
            elif isinstance(vis, trimesh.visual.color.ColorVisuals) and vis.kind == "face":
                fc = np.asarray(vis.face_colors, np.float32)[:, :3] / 255.0  # face colours -> unshared vertices
                V, F = V[F].reshape(-1, 3), np.arange(len(F) * 3).reshape(-1, 3)
                kind, kw = "vcol", {"vcol": np.repeat(fc, 3, 0)}
        except Exception:
            kind, kw = "const", {}
        out.append((V, F, kind, kw))
    return out


def _scene_meshes(s):
    import trimesh
    for node in s.graph.nodes_geometry:
        T, gname = s.graph[node]
        g = s.geometry[gname]
        if isinstance(g, trimesh.Trimesh):
            yield node, (g, T)


def align_glb(glb_parts, V_obj):
    """Similarity (identity rotation) taking the GLB frame to object_mesh.obj's: centre the bounding boxes, scale by
    their diagonals. Returns (s, c_glb, c_obj, chamfer_rel) with chamfer relative to the object's diagonal."""
    from scipy.spatial import cKDTree
    Vg = np.concatenate([p[0] for p in glb_parts])
    cg, co = (Vg.max(0) + Vg.min(0)) / 2, (V_obj.max(0) + V_obj.min(0)) / 2
    dg, do = np.linalg.norm(Vg.max(0) - Vg.min(0)), np.linalg.norm(V_obj.max(0) - V_obj.min(0))
    s = do / max(dg, 1e-12)
    rng = np.random.default_rng(0)
    a = (Vg[rng.choice(len(Vg), min(len(Vg), 20000), replace=False)] - cg) * s + co
    b = V_obj[rng.choice(len(V_obj), min(len(V_obj), 20000), replace=False)]
    ch = (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2 / do  # vertex sets: a loose check
    return s, cg, co, float(ch)


# --------------------------------------------------------------------------------------------------- environment
class Env:
    """HDRI panorama (z-up equirect), exposure-normalised; sun = brightest region, ambient = mean radiance."""

    def __init__(self, path, rng, yaw=None, exposure=None):
        import cv2
        hdr = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
        if hdr.shape[1] > 2048:
            hdr = cv2.resize(hdr, (2048, 1024), interpolation=cv2.INTER_AREA)
        lum = hdr @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        k = 0.18 / max(float(np.median(lum)), 1e-6) * (exposure if exposure else rng.uniform(0.5, 1.4))
        self.img = hdr * k
        self.k, self.path = k, str(path)  # the Cycles renderer uses the same exposure as world strength
        self.yaw = rng.uniform(0, 2 * np.pi) if yaw is None else yaw
        small = cv2.resize(self.img, (64, 32), interpolation=cv2.INTER_AREA)
        sl = small @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        sl[16:] = 0  # sun above the horizon only
        iy, ix = np.unravel_index(np.argmax(sl), sl.shape)
        self.sun_dir = self._dir((ix + 0.5) / 64, (iy + 0.5) / 32)
        if self.sun_dir[2] < 0.25:  # low or no sun (indoor): a key light from above at a random azimuth
            az, el = rng.uniform(0, 2 * np.pi), rng.uniform(0.5, 1.3)
            self.sun_dir = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        peak, mean = float(sl.max()), float(sl[:16].mean())
        self.sun = np.clip(small.reshape(-1, 3).mean(0) / max(small.reshape(-1, 3).mean(), 1e-6), 0.6, 1.4) \
            * np.clip(peak / max(mean, 1e-6) * 0.15, 0.4, 2.0)
        self.amb = np.clip(self.img.reshape(-1, 3).mean(0), 0.02, 1.0)

    def _dir(self, u, v):
        lon = (u - 0.5) * 2 * np.pi - self.yaw
        lat = (0.5 - v) * np.pi
        return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

    def lookup(self, d):
        lon = np.arctan2(d[:, 1], d[:, 0]) + self.yaw
        lat = np.arcsin(np.clip(d[:, 2], -1, 1))
        h, w = self.img.shape[:2]
        x = ((lon / (2 * np.pi) + 0.5) % 1.0) * w - 0.5
        y = np.clip((0.5 - lat / np.pi) * h - 0.5, 0, h - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        x0, x1 = x0 % w, (x0 + 1) % w
        y1 = np.minimum(y0 + 1, h - 1)
        im = self.img
        return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x1] * fx * (1 - fy) + im[y1, x0] * (1 - fx) * fy
                + im[y1, x1] * fx * fy)


# --------------------------------------------------------------------------------------------------- geometry
def boundary_loop(F):
    """Vertex ids on the open boundary edges of a mesh (MANO: the wrist opening)."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return np.unique(u[c == 1])


def frustum(rings, segs=28):
    """rings: list of (centre (3,), axis a (3,), axis b (3,), ra, rb) -> (V, F) tube with capped ends."""
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    V = []
    for c, a, b, ra, rb in rings:
        V.append(c + np.cos(th)[:, None] * a * ra + np.sin(th)[:, None] * b * rb)
    V = np.concatenate(V)
    F = []
    for r in range(len(rings) - 1):
        for i in range(segs):
            j = (i + 1) % segs
            p, q, s_, t = r * segs + i, r * segs + j, (r + 1) * segs + i, (r + 1) * segs + j
            F += [(p, s_, q), (q, s_, t)]
    n = len(V)
    V = np.concatenate([V, [rings[0][0], rings[-1][0]]])
    for i in range(segs):
        j = (i + 1) % segs
        F += [(n, j, i), (n + 1, (len(rings) - 1) * segs + i, (len(rings) - 1) * segs + j)]
    return V, np.asarray(F, np.int64)


def make_arm(hand_V, hand_F, joints, rng, up=np.array([0, 0, 1.0]), cut=None, width=1.0, L1=None, L2=None):
    """Forearm + upper arm (world frame) attached at MANO's wrist opening.
    cut: None (one forearm piece) or a fraction of the forearm from the wrist where a sleeve starts; width scales the
    radii; L1 / L2 forearm / upper-arm lengths (m). Returns (forearm_skin (V,F), forearm_sleeve (V,F) or None,
    upper (V,F))."""
    loop = hand_V[boundary_loop(hand_F)]
    c0 = loop.mean(0)
    X = loop - c0
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    a, b, n = vt[0], vt[1], vt[2]
    fingers = joints[[1, 4, 7, 10]].mean(0)
    d = n if np.dot(n, c0 - fingers) > 0 else -n
    d = d / np.linalg.norm(d)
    ra = max(np.abs(X @ a).max(), 0.02) * 1.03
    rb = max(np.abs(X @ b).max(), 0.015) * 1.03
    L1 = rng.uniform(0.22, 0.28) if L1 is None else L1
    start = c0 - d * 0.012  # overlap the wrist so the opening is covered
    prof = lambda s: (1.0 + (width - 1.0) * min(s / 0.3, 1.0)) * np.interp(s, [0, 0.3, 0.65, 1.0], [1.0, 1.06, 1.2, 1.28])
    ring = lambda s, g=1.0: (start + d * (s * (L1 + 0.012)), a, b, ra * prof(s) * g, rb * prof(s) * g * (1 + 0.25 * s))
    if cut is None:
        skin_p, sleeve = frustum([ring(s) for s in (0.0, 0.3, 0.65, 1.0)]), None
    else:
        ss = [s for s in (0.0, 0.3, 0.65) if s < cut] + [cut]
        skin_p = frustum([ring(s) for s in ss])
        g = rng.uniform(1.12, 1.3)  # a sleeve stands off the skin
        sleeve = frustum([ring(cut - 0.01, g)] + [ring(s, g) for s in (0.65, 1.0) if s > cut])
    elbow = start + d * (L1 + 0.012)
    d2 = d + up * rng.uniform(0.4, 1.6) + rng.normal(0, 0.3, 3)
    d2 = d2 / np.linalg.norm(d2)
    a2 = np.cross(d2, b)
    a2 = a2 / max(np.linalg.norm(a2), 1e-9)
    b2 = np.cross(a2, d2)
    L2 = rng.uniform(0.25, 0.32) if L2 is None else L2
    r2 = max(ra, rb) * 1.3 * width * (1.2 if cut is not None else 1.0)
    upper = [(elbow - d2 * 0.02, a2, b2, r2, r2 * 0.95), (elbow + d2 * L2 * 0.5, a2, b2, r2 * 1.1, r2),
             (elbow + d2 * L2, a2, b2, r2 * 1.2, r2 * 1.1)]
    return skin_p, sleeve, frustum(upper)


def look_at(C, target, up=np.array([0, 0, 1.0]), roll=0.0):
    """OpenCV world->camera R, t for a camera at C looking at target."""
    z = target - C
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, np.array([1.0, 0, 0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    if roll:
        cr, sr = np.cos(roll), np.sin(roll)
        R = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]]) @ R
    return R, -R @ C


# --------------------------------------------------------------------------------------------------- render
def render(parts, env, K, R, t, H, W, ss=2, rng=None, shadows=True):
    """Shaded RGB (H, W, 3) uint8 of parts (world frame) seen by camera (K, R, t world->camera)."""
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    from trimesh.triangles import points_to_barycentric
    rng = rng or np.random.default_rng(0)
    Vs, Fs, owner, off = [], [], [], 0
    for i, p in enumerate(parts):
        Vs.append(p.V)
        Fs.append(p.F + off)
        owner.append(np.full(len(p.F), i, np.int32))
        off += len(p.V)
    mesh = trimesh.Trimesh(np.concatenate(Vs), np.concatenate(Fs), process=False)
    own = np.concatenate(owner)
    foff = np.cumsum([0] + [len(p.F) for p in parts])
    ix = RayMeshIntersector(mesh)
    # rays (ss x ss stratified jitter per pixel)
    u, v = np.meshgrid(np.arange(W * ss), np.arange(H * ss))
    u = (u + rng.uniform(0.2, 0.8, u.shape)) / ss
    v = (v + rng.uniform(0.2, 0.8, v.shape)) / ss
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    d = dc @ R  # camera -> world (R^T d)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    C = -R.T @ t
    o = np.broadcast_to(C, d.shape).copy()
    out = env.lookup(d).astype(np.float64)
    tri, ray, loc = ix.intersects_id(o, d, multiple_hits=False, return_locations=True)
    if len(tri):
        bary = points_to_barycentric(mesh.triangles[tri], loc)
        col = np.zeros((len(tri), 3))
        nrm = np.zeros((len(tri), 3))
        spec = np.zeros(len(tri))
        pid = own[tri]
        for i, p in enumerate(parts):
            m = pid == i
            if not m.any():
                continue
            lt = tri[m] - foff[i]
            col[m] = p.albedo(lt, bary[m])
            nrm[m] = p.normal(lt, bary[m])
            spec[m] = p.spec
        flip = np.einsum("nc,nc->n", nrm, d[ray]) > 0
        nrm[flip] *= -1
        L = env.sun_dir / np.linalg.norm(env.sun_dir)
        ndl = np.clip(nrm @ L, 0, 1)
        lit = np.ones(len(tri))
        if shadows:
            cand = ndl > 0
            so = loc[cand] + nrm[cand] * 2e-4
            hit = ix.intersects_any(so, np.broadcast_to(L, so.shape).copy())
            lit[np.nonzero(cand)[0][hit]] = 0.0
        hemi = 0.55 + 0.45 * np.clip(nrm[:, 2], -1, 1)  # sky from above, bounce from below
        h = -d[ray] + L
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        sp = spec * np.power(np.clip(np.einsum("nc,nc->n", nrm, h), 0, 1), 40) * lit
        shade = col * (env.amb[None] * hemi[:, None] * 1.6 + env.sun[None] * (ndl * lit)[:, None] * 1.1) \
            + sp[:, None] * env.sun[None]
        out[ray] = shade
    img = out.reshape(H * ss, W * ss, 3)
    img = img / (1 + img * 0.35)  # soft shoulder
    img = img.reshape(H, ss, W, ss, 3).mean((1, 3))
    return (lin_to_srgb(img) * 255 + 0.5).astype(np.uint8)


def degrade(img, rng):
    """Camera-ish degradations: slight blur, sensor noise, JPEG round trip happens at write time."""
    import cv2
    x = img.astype(np.float32)
    if rng.random() < 0.7:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 0.9))
    x += rng.normal(0, rng.uniform(1.0, 4.0), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)
