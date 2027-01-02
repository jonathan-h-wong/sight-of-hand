"""M2 synthetic set v2: ForeHOI scenes re-rendered at DexYCB framing (scripts/m2/scene_render.py), B0 sample layout.

Why: the v1 set used ForeHOI's own renders, close-ups (the hand fills half the image) with no forearm, one object and a
black background; the prompted amodal head trained on them did not transfer (DexYCB box IoU 0.24 / 0.28 vs 0.81 /
0.78 for v2). Here the same ForeHOI frames (the m2_forehoi_v1 index: clip, frame, kind, penetration audit) are
rebuilt from scene data:
  camera     640 x 480, f 615 (DexYCB-like), 0.45-1.1 m from the hand-object centre, elevation 15-70 deg, the pair
             anywhere in the frame; the hand ends up about 60-140 px across (DexYCB val: 60-130, 5-95 %)
  forearm    + upper arm from MANO's wrist (skin, optional sleeve); labelled as nothing (DexYCB masks are MANO only)
  objects    the Objaverse GLB (texture) of the held object; 0-4 distractor objects (other train/val objects of the
             same split, their GraspXL scale) standing on a table; a table plane with a tiled texture
  world      Poly Haven HDRI panorama behind, its sun and ambient for shading, shadows
One image per index row (a new camera each). GraspXL's world is z-up (objects lift along +z); the table sits at the
held object's lowest point at frame 0, lowered if the hand or forearm would pass through it.

Per image (shard tar, B0 names, as forehoi_build.py): <key>.jpg, <key>.png (label 1 hand, 2 object, visible), <key>.npz
(hand_v, joints, obj_pose, obj_v, obj_f, K (640 x 480), side, uid), <key>.am.png (amodal hand, amodal object, visible
hand, visible object). Refs (INSID3): per clip --refs scenes at frame 0 (hand still >= 60 mm away) from new cameras
with object and hand both >= 90 % visible: refs/<clip>_r<i>.jpg, _hand.png, _obj.png.

    python synth_scene_build.py --src s3://xray-hands/train/m2_forehoi_v1 --out s3://xray-hands/train/m2_scene_v2 \
        --hdri /workspace/hdri --part 0/4 --workers 30
    python synth_scene_build.py --out s3://xray-hands/train/m2_scene_v2 --merge
"""
import argparse
import gzip
import io
import json
import os
import sys
import time
import zlib
from collections import namedtuple
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import forehoi_build as FB  # noqa: E402
import scene_render as SR  # noqa: E402
from sight_of_hand.b0 import geometry as G  # noqa: E402

H, W, FOC = 480, 640, 615.0
OBJV = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
_W = {}


def rd_s3(uri):
    import boto3
    bk, key = uri[5:].split("/", 1)
    return boto3.client("s3").get_object(Bucket=bk, Key=key)["Body"].read()


def obj_paths():
    return json.loads(gzip.decompress(FB.fetch(f"{OBJV}/object-paths.json.gz")))


class Assets:
    """Per-worker cache: uid -> (glb parts aligned to object_mesh.obj's frame, V_obj, F_obj, chamfer)."""

    def __init__(self, paths, clip_of, cap=28, glb_dir=None):
        self.paths, self.clip_of, self.cap, self.c = paths, clip_of, cap, {}
        self.glb_dir, self.align = glb_dir, {}

    def get(self, uid):
        if uid in self.c:
            return self.c[uid]
        import trimesh
        gx = self.clip_of[uid]
        if gx == "gk":  # GraspKit (--grasps gk): a TRELLIS object, graspkit_prep.py's visual.glb (z-up, metres, at rest)
            p = Path(_W["cfg"]["gk_prep"]) / uid / "visual.glb"
            data = p.read_bytes()
            parts = SR.load_glb(data)
            if not parts:
                raise RuntimeError(f"empty glb {uid}")
            V0 = np.concatenate([q[0] for q in parts])
            F0 = np.concatenate([q[1] + o for q, o in zip(parts, np.cumsum([0] + [len(q[0]) for q in parts[:-1]]))])
            if self.glb_dir:
                self.align[uid] = (str(p), 1.0, np.zeros(3), np.zeros(3))
            if len(self.c) >= self.cap:
                self.c.pop(next(iter(self.c)))
            self.c[uid] = (parts, V0, F0, 0.0)
            return self.c[uid]
        if isinstance(gx, tuple):  # GraspXL tabletop (--grasps gxl): the mesh in the subset's npz of (split, size)
            import gxl_tabletop as GT
            z = np.load(io.BytesIO(GT.read_s3(GT.npz_key(*gx, uid))))
            om = trimesh.load(io.BytesIO(z["obj"].tobytes()), file_type="obj", process=False, force="mesh")
        else:
            om = trimesh.load(io.BytesIO(FB.fetch(f"{FB.HF}/{gx}/object_mesh.obj")), file_type="obj",
                              process=False, force="mesh")
        V0, F0 = np.asarray(om.vertices, np.float64), np.asarray(om.faces, np.int64)
        data = FB.fetch(f"{OBJV}/{self.paths[uid]}")
        parts = SR.load_glb(data)
        if not parts:
            raise RuntimeError(f"empty glb {uid}")
        s, cg, co, ch = SR.align_glb(parts, V0)
        parts = [((V - cg) * s + co, F, k, kw) for V, F, k, kw in parts]
        if self.glb_dir:  # the Cycles renderer imports the GLB itself (full PBR materials)
            p = Path(self.glb_dir) / f"{uid}.glb"
            if not p.exists():
                tmp = p.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(data)
                tmp.replace(p)
            self.align[uid] = (str(p), s, cg, co)
        if len(self.c) >= self.cap:
            self.c.pop(next(iter(self.c)))
        self.c[uid] = (parts, V0, F0, ch)
        return self.c[uid]

    def placement(self, uid, A, b):
        """4x4 taking the GLB's own (glTF) frame to the world, for parts placed as V_aligned @ A.T + b."""
        path, s, cg, co = self.align[uid]
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = s * A, A @ (co - s * cg) + b
        return {"path": path, "M": M.tolist(), "uid": uid}


def _winit(mano_dir, cfg, paths, clip_of, pool_uids):
    try:
        from hoiaudit.sources import common
        common.MANO_DIR = Path(mano_dir)
        mano = common.mano("right", False)
    except ImportError:  # local development only (see mano_np.py)
        import mano_np
        mano = mano_np.Mano(mano_dir, "right")
    cyc = cfg.get("renderer") in ("cycles", "infinigen")
    _W.update(mano=mano, cfg=cfg, assets=Assets(paths, clip_of, glb_dir=cfg.get("glb_dir") if cyc else None),
              pool=pool_uids, hdris=sorted(str(p) for p in Path(cfg["hdri"]).glob("*.hdr")),
              indoor=_indoor(cfg["hdri"]))
    if cyc:
        _W["skins"] = HandSkins(cfg["hand_tex"], cfg["uv_dir"])
        rooms = sorted(str(p) for p in Path(cfg["rooms"]).glob("*.blend")) if cfg["renderer"] == "infinigen" else None
        _W["blender"] = BlenderWorker(cfg["blender"], cfg["samples"], cfg["device"], rooms)


class HandSkins:
    """Scanned hand textures (bake_hand_textures.py): albedo + crease height in a MANO UV layout, per-corner UVs."""

    def __init__(self, tex_dir, uv_dir):
        import cv2
        import bake_hand_textures as BH
        self.dir = Path(tex_dir)
        self.idx = json.loads((self.dir / "index.json").read_text())
        self.uv, self.mean = {}, {}
        # ForeHOI hands are always right MANO hands, with the right UV obj's face order (== mano.faces). A left scan's
        # texture goes on them mirrored: MANO left/right share vertex ids and face vertex sets (not order or winding),
        # so each right-face corner takes the left UV of the same vertex in the same face.
        _, f_r, _ = BH.read_uv_obj(Path(uv_dir) / "MANO_UV_right.obj")
        self.uvobj, self._uvc = {}, {}
        for side in ("right", "left"):
            self.uvobj[side] = BH.read_uv_obj(Path(uv_dir) / f"MANO_UV_{side}.obj")
            cuv = self.uv_for(side, f_r).reshape(-1, 3, 2)
            self.uv[side] = cuv.reshape(-1, 2)
            m = np.zeros((256, 256), np.uint8)
            for tri in cuv:
                cv2.fillConvexPoly(m, np.stack([tri[:, 0] * 256, (1 - tri[:, 1]) * 256], -1).astype(np.int32), 1)
            self.cover = getattr(self, "cover", {})
            self.cover[side] = m > 0
        for r in self.idx:
            a = cv2.imread(str(self.dir / f"{r['name']}_albedo.png"))[..., ::-1]
            a = cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA)
            self.mean[r["name"]] = SR.srgb_to_lin(a[self.cover[r["side"]]].mean(0) / 255.0)  # linear albedo

    def uv_for(self, tex_side, faces):
        """Per-corner UVs of a tex_side scan texture for a MANO mesh with these faces (either hand's faces: MANO
        left / right share vertex ids and face vertex sets, so a texture goes on the other hand mirrored)."""
        key = (tex_side, hash(np.asarray(faces).tobytes()))
        if key not in self._uvc:
            vt, f, ft = self.uvobj[tex_side]
            row = {tuple(sorted(x)): i for i, x in enumerate(f)}
            cuv = np.zeros((len(faces), 3, 2), np.float32)
            for j, tri in enumerate(faces):
                i = row[tuple(sorted(tri))]
                for c in range(3):
                    cuv[j, c] = vt[ft[i, list(f[i]).index(tri[c])]]
            self._uvc[key] = cuv.reshape(-1, 2)
        return self._uvc[key]

    def pick(self, rng):
        """(spec dict, UV per corner, the skin's mean linear albedo after tinting) for one hand."""
        r = self.idx[int(rng.integers(len(self.idx)))]
        mean = self.mean[r["name"]]
        if rng.random() < 0.5:  # re-tone to a palette skin colour (the MANO subjects span few skin tones)
            tgt = SR.srgb_to_lin(skin(rng))
            tint = np.clip(tgt / np.maximum(mean, 1e-3), 0.25, 2.5)
        else:
            tint = rng.uniform(0.9, 1.1) * rng.uniform(0.97, 1.03, 3)
        spec = {"albedo": str(self.dir / f"{r['name']}_albedo.png"), "height": str(self.dir / f"{r['name']}_height.png"),
                "tint": [float(x) for x in tint], "sss": float(rng.uniform(0.15, 0.45)),
                "rough": float(rng.uniform(0.38, 0.6)), "bump": float(rng.uniform(0.6, 1.2)), "tex": r["name"],
                "tex_side": r["side"]}
        return spec, self.uv[r["side"]], np.clip(mean * tint, 0, 1)


class BlenderWorker:
    """One persistent Blender (cycles_worker.py) per builder worker; specs in on stdin, '@@CYCLES@@' replies out."""

    def __init__(self, blender, samples, device, rooms=None):
        import random
        import tempfile
        self.tmp = Path(tempfile.mkdtemp(prefix="cyc_"))
        th = ["-t", os.environ["CYC_THREADS"]] if os.environ.get("CYC_THREADS") else []  # Blender's own thread cap
        self.blender, self.th = blender, th
        self.args = ["--python", str(HERE / "cycles_worker.py"), "--", "--device", device, "--samples", str(samples)]
        self.rooms, self.rr = rooms, random.Random(os.getpid() * 7919 + int(time.time()))
        self.n, self.first, self.clips, self.room = 0, True, 0, None
        self._start()

    def _start(self):
        import subprocess
        for _ in range(8):  # --renderer infinigen: a random room per Blender; one with too few tabletops is skipped
            cmd = [self.blender, "-b"]
            if self.rooms:
                self.room = self.rooms[self.rr.randrange(len(self.rooms))]
                cmd += [self.room]
            cmd += ["-noaudio", *self.th, *self.args]
            if self.rooms:
                cmd += ["--room", str(self.rr.randrange(1 << 20))]
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1)
            self.buf = b""  # stdout is read raw (os.read): a buffered readline() can hold a reply select() never sees
            msg = self._wait("READY", 600)
            self.first = True
            if not self.rooms or (msg.startswith("READY") and int((msg.split() + ["0"])[1]) >= 30):
                return
            print(f"[cyc] {os.getpid()} room {Path(self.room).stem}: {msg[:80]}; another room", flush=True)
            self.p.kill()
            self.p.wait(30)
        raise RuntimeError("no usable room")

    def restart(self):
        """After a timeout or a crash: a fresh Blender, so a late reply can never answer a later request."""
        try:
            self.p.kill()
            self.p.wait(30)
        except Exception:
            pass
        self._start()

    def _wait(self, what, timeout):
        import select
        t0 = time.time()
        tail = []
        fd = self.p.stdout.fileno()
        while time.time() - t0 < timeout:
            while b"\n" in self.buf:  # complete lines first, then the pipe
                raw, self.buf = self.buf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace").rstrip()
                tail = (tail + [line])[-20:]
                if line.startswith("@@CYCLES@@"):
                    msg = line.split(" ", 1)[1].strip()
                    if msg.startswith(what) or msg.startswith("ERR"):
                        return msg
            r, _, _ = select.select([fd], [], [], 5)
            if not r:
                if self.p.poll() is not None:
                    break
                continue
            data = os.read(fd, 1 << 16)
            if not data:
                break
            self.buf += data
        raise RuntimeError(f"blender worker: no {what} in {timeout}s; last output: {' | '.join(tail)[-800:]}")

    def render(self, spec, arrays, timeout=90, retry=True):
        """Frames take ~2-5 s on a GPU; a rare Cycles hang (seen at the first sample, under several Blenders per GPU)
        costs `timeout`, then a fresh Blender and one retry."""
        try:
            return self._render(spec, arrays, timeout)
        except BrokenPipeError as e:  # the Blender died between frames: a fresh one, then the retry below
            if not retry:
                raise
            self.restart()
            print(f"[cyc] {os.getpid()} retry after: {e!r}", flush=True)
            return self._render(spec, arrays, timeout)
        except RuntimeError as e:
            if not retry or "no OK" not in str(e):
                raise
            print(f"[cyc] {os.getpid()} retry after: {str(e)[:120]}", flush=True)
            return self._render(spec, arrays, timeout)

    def _render(self, spec, arrays, timeout):
        import cv2
        if self.first:
            timeout = max(timeout, 300)  # this Blender's first frame: GPU kernels / the room's BVH may still be loading
            self.first = False
        self.n += 1
        sp, out = self.tmp / f"s{self.n}.npz", self.tmp / f"r{self.n}.png"
        spec["out"] = str(out)
        np.savez(sp, meta=json.dumps(spec), **arrays)
        self.p.stdin.write(f"{sp}\n")
        self.p.stdin.flush()
        try:
            while True:  # replies name their output: skip any stale one
                msg = self._wait("OK", timeout)
                if msg.startswith("ERR") or msg.split()[1] == str(out):
                    break
        except RuntimeError:
            self.restart()
            raise
        if msg.startswith("ERR"):
            raise RuntimeError(f"cycles: {msg[:600]}")
        if os.environ.get("CYC_LOG"):
            print(f"[cyc] {os.getpid()} r{self.n} {msg.split()[-1]}s", flush=True)
        img = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
        if img is None:
            self.restart()
            raise RuntimeError(f"cycles: no image at {out} ({msg[:200]})")
        img = np.concatenate([img[..., 2::-1], img[..., 3:]], -1).copy()  # RGB, or RGBA with a transparent film
        for f in (sp, out):
            f.unlink(missing_ok=True)
        for f in self.tmp.glob(f"t{self.n}_*.png"):
            f.unlink(missing_ok=True)
        return img


def _indoor(d):
    names = set((HERE / "polyhaven_indoor.txt").read_text().split())
    return sorted(str(p) for p in Path(d).glob("*.hdr") if p.name.rsplit("_", 1)[0] in names)


def pick_hdri(rng):
    """Mostly indoor panoramas (DexYCB, HO3D and most hand-object footage are indoors)."""
    pool = _W["indoor"] if _W["indoor"] and rng.random() < 0.8 else _W["hdris"]
    return pool[int(rng.integers(len(pool)))]


# --------------------------------------------------------------------------------------------------- textures
def table_texture(rng, hdris):
    import cv2
    k = rng.random()
    n = 256
    if k < 0.4:  # dark cloth (DexYCB's black table cover)
        base = rng.uniform(0.03, 0.14) * np.array([1, 1, 1]) * rng.uniform(0.9, 1.1, 3)
        noise = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.2)[..., None]
        img = base * (1 + 0.25 * noise)
    elif k < 0.7:  # wood-like stripes
        base = np.array([rng.uniform(0.35, 0.75), rng.uniform(0.22, 0.5), rng.uniform(0.1, 0.3)])
        x = np.linspace(0, rng.uniform(8, 30), n)[None, :] + cv2.GaussianBlur(
            rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 6) * 3
        img = base * (0.8 + 0.2 * np.sin(x)[..., None])
    elif k < 0.85:  # plain colour
        img = np.ones((n, n, 3)) * rng.uniform(0.15, 0.9, 3)
    elif not hdris:
        img = np.ones((n, n, 3)) * 0.5
    else:  # a patch of a photo (tone-mapped HDRI)
        hdr = cv2.imread(hdris[int(rng.integers(len(hdris)))], cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)[..., ::-1]
        hdr = hdr / max(float(np.median(hdr)), 1e-6) * 0.25
        y, x = int(rng.integers(hdr.shape[0] // 2, hdr.shape[0] - n)), int(rng.integers(0, hdr.shape[1] - n))
        img = SR.lin_to_srgb(hdr[y:y + n, x:x + n] / (1 + hdr[y:y + n, x:x + n]))
    return np.clip(img, 0, 1).astype(np.float32)


def skin(rng):
    c = SR.SKIN[int(rng.integers(len(SR.SKIN)))] * rng.uniform(0.94, 1.06) * rng.uniform(0.97, 1.03, 3)
    return np.clip(c, 0, 1)


def vnoise(V, rng, amp=0.1):
    """Smooth multiplicative albedo variation (blotches at a few cm plus finer mottling)."""
    out = np.ones(len(V))
    for sc, a in ((30, amp), (120, amp * 0.5)):
        f = rng.normal(0, sc, (3, 4))
        out += a * np.sin(V @ f + rng.uniform(0, 2 * np.pi, 4)).mean(1)
    return out


# --------------------------------------------------------------------------------------------------- scene
GLB_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)


def sleeve_colour(rng):
    k = rng.random()
    if k < 0.45:  # grey / black / white / navy, the common shirt colours
        c = np.array([1, 1, 1]) * rng.choice([0.06, 0.12, 0.25, 0.45, 0.7, 0.85]) * rng.uniform(0.9, 1.1, 3)
        return np.clip(c + (np.array([0.0, 0.03, 0.12]) if rng.random() < 0.2 else 0), 0, 1)
    return rng.uniform(0.05, 0.9, 3)


def add_occluder(sc, rng, C, hand_V, dparts, dV, Rb, uid=None):
    """Stand an object on the table between the camera at C and the hand, tall enough to hide part of it."""
    hc = hand_V.mean(0)
    u = rng.uniform(0.15, 0.45)
    Q = hc + u * (C - hc)
    h = (Q[2] - sc["table_z"]) * rng.uniform(0.95, 1.5)
    if h < 0.04:
        return False
    ang = rng.uniform(0, 2 * np.pi)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    Rd = Rz @ (GLB_UP if Rb is None else Rb)
    dw = dV @ Rd.T
    s = np.clip(h / max(np.ptp(dw[:, 2]), 1e-3), 0.3, 3.0)
    if np.ptp(dw[:, :2], 0).max() * s > 0.45:
        return False
    Rd = s * Rd
    dw = dV @ Rd.T
    tdz = np.array([*(Q[:2] - dw[:, :2].mean(0)), sc["table_z"] - dw[:, 2].min()])
    ow = dw + tdz
    if np.linalg.norm(ow - C, axis=1).min() < 0.2:
        return False
    for a in [hand_V] + sc["ho"][1:] + [sc["ov"]]:  # no interpenetration with the arm / held object
        lo, hi = ow.min(0) - 0.01, ow.max(0) + 0.01
        if ((a >= lo) & (a <= hi)).all(1).any():
            return False
    for V, F, kind, kw in dparts:
        sc["parts"].append(SR.Part(V @ Rd.T + tdz, F, "other", kind, **kw))
    sc["others"].append(ow)
    if uid is not None:
        sc["glbs"].append((uid, Rd, tdz))
    return True


def arm_meshes(rng, hand_V, hand_F, joints, tone):
    """Forearm / upper arm / sleeve: Embree parts and Cycles mesh specs. Returns (parts, cyc, forearm V, upper V,
    sleeve (V, F) or None)."""
    parts, cyc = [], []
    # arm: bare to the shoulder / short sleeve / long sleeve cut somewhere on the forearm (DexYCB has all three)
    r = rng.random()
    cut = rng.uniform(0.25, 0.95) if r > 0.65 else None
    (fa, fF), sl, (ua, uF) = SR.make_arm(hand_V, hand_F, joints, rng, cut=cut, width=rng.uniform(0.9, 1.3),
                                          L1=rng.uniform(0.22, 0.30), L2=rng.uniform(0.25, 0.45))
    sc = sleeve_colour(rng)
    atone = np.clip(tone * rng.uniform(0.92, 1.05) * rng.uniform(0.98, 1.02, 3), 0, 1)
    parts.append(SR.Part(fa, fF, "arm", "vcol", vcol=np.clip(atone[None] * vnoise(fa, rng, rng.uniform(0.06, 0.2))
                                                              [:, None], 0, 1), spec=rng.uniform(0.03, 0.1)))
    ucol = atone if r < 0.35 else sc
    parts.append(SR.Part(ua, uF, "arm", "vcol", vcol=np.clip(ucol[None] * vnoise(ua, rng, 0.12)[:, None], 0, 1),
                         spec=0.02))
    if sl is not None:
        parts.append(SR.Part(sl[0], sl[1], "arm", "vcol", vcol=np.clip(sc[None] * vnoise(sl[0], rng, 0.12)[:, None],
                                                                      0, 1), spec=0.02))
    lin = lambda c: [float(x) for x in SR.srgb_to_lin(np.clip(c, 0, 1))]  # noqa: E731
    skin_m = {"rough": float(rng.uniform(0.4, 0.6)), "sss": float(rng.uniform(0.15, 0.4)), "noise": 0.25}
    cloth = {"rough": float(rng.uniform(0.75, 0.95)), "sheen": float(rng.uniform(0.2, 0.8)), "spec": 0.3,
             "noise": 0.15}
    cyc.append({"name": "arm", "V": fa, "F": fF, "colour": lin(atone), **skin_m})
    cyc.append({"name": "arm" if r < 0.35 else "sleeve", "V": ua, "F": uF, "colour": lin(ucol),
                **(skin_m if r < 0.35 else cloth)})
    if sl is not None:
        cyc.append({"name": "sleeve", "V": sl[0], "F": sl[1], "colour": lin(sc), **cloth})
    return parts, cyc, fa, ua, sl


def build_scene(rng, hand_V, hand_F, joints, obj_parts, Ro, to, V0, F0, rest_R, rest_t, distract, hdris,
                with_hand=True, obj_uid=None):
    """World-frame parts and plain meshes for masks. Returns dict(parts, hand, obj, occluders, table_z, centre)."""
    parts, glbs, cyc = [], [], []
    tone = skin(rng)
    ho = []
    hand_skin = None
    if with_hand and "skins" in _W:  # Cycles: a scanned skin; the arm takes its mean colour
        hand_skin = _W["skins"].pick(rng)
        tone = SR.lin_to_srgb(hand_skin[2])
    if with_hand:
        parts.append(SR.Part(hand_V, hand_F, "hand", "vcol", vcol=np.clip(tone[None] * vnoise(hand_V, rng)[:, None],
                                                                             0, 1), spec=0.08))
        rest_z = (V0 @ rest_R.T + rest_t)[:, 2].min()
        for _ in range(8 if _W["cfg"].get("grasps") in ("gxl", "gk") else 1):  # tabletop grasps: a forearm above the table
            ap, ac, fa, ua, sl = arm_meshes(rng, hand_V, hand_F, joints, tone)
            if fa[:, 2].min() >= rest_z - 0.003:
                break
        parts += ap
        cyc += ac
        ho += [hand_V, fa, ua] + ([sl[0]] if sl is not None else [])
    ov = V0 @ Ro.T + to
    gV, gF, off = [], [], 0
    glbs.append((obj_uid, Ro, to))
    for V, F, kind, kw in obj_parts:
        parts.append(SR.Part(V @ Ro.T + to, F, "obj", kind, **kw))
        gV.append(V @ Ro.T + to)
        gF.append(F + off)
        off += len(V)
    rest = V0 @ rest_R.T + rest_t
    tz = rest[:, 2].min()
    if with_hand:  # lowered under a hand / forearm that would pass through it (ForeHOI: hands come from anywhere)
        low = min(hand_V[:, 2].min(), fa[:, 2].min())
        tz = min(tz, low - 0.003)
    centre = np.concatenate([hand_V, ov]).mean(0) if with_hand else ov.mean(0)
    # distractors on the table
    placed = [(ov[:, :2].mean(0), np.ptp(ov[:, :2], 0).max() / 2 + 0.03)]
    if with_hand:
        placed.append((hand_V[:, :2].mean(0), 0.09))
    others = []
    for dparts, dV, Rb, dsc, duid in distract:
        ang = rng.uniform(0, 2 * np.pi)
        Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
        Rd = dsc * (Rz @ (GLB_UP if Rb is None else Rb))  # GLB +y up -> world +z, or the held object's rest pose
        dw = dV @ Rd.T
        rad = np.ptp(dw[:, :2], 0).max() / 2 + 0.02
        for _ in range(20):
            r, th = rng.uniform(0.12, 0.5), rng.uniform(0, 2 * np.pi)
            xy = placed[0][0] + r * np.array([np.cos(th), np.sin(th)])
            if all(np.linalg.norm(xy - c) > rad + cr for c, cr in placed):
                tdz = np.array([*(xy - dw[:, :2].mean(0)), tz - dw[:, 2].min()])
                for V, F, kind, kw in dparts:
                    parts.append(SR.Part(V @ Rd.T + tdz, F, "other", kind, **kw))
                glbs.append((duid, Rd, tdz))
                others.append(dV @ Rd.T + tdz)
                placed.append((xy, rad))
                break
    # table
    cx, cy = placed[0][0] + rng.uniform(-0.15, 0.15, 2)
    sx, sy = rng.uniform(1.0, 1.8), rng.uniform(0.7, 1.3)
    tile = rng.uniform(0.25, 0.7)
    TV = np.array([[cx - sx / 2, cy - sy / 2, tz], [cx + sx / 2, cy - sy / 2, tz], [cx + sx / 2, cy + sy / 2, tz],
                   [cx - sx / 2, cy + sy / 2, tz]])
    TF = np.array([[0, 1, 2], [0, 2, 3]])
    timg = table_texture(rng, hdris)
    parts.append(SR.Part(TV, TF, "table", "tex", uv=TV[:, :2] / tile, image=timg, spec=0.03, smooth=False))
    if _W["cfg"].get("renderer") != "infinigen":  # an Infinigen room brings its own table (masks keep this plane)
        cyc.append({"name": "table", "V": TV, "F": TF, "UV": (TV[:, :2] / tile)[TF].reshape(-1, 2), "image": timg,
                    "colour": [0.5, 0.5, 0.5], "rough": float(rng.uniform(0.35, 0.9)), "spec": 0.4, "smooth": False})
    return {"parts": parts, "ov": ov, "glb": (np.concatenate(gV), np.concatenate(gF)), "centre": centre, "table_z": tz,
            "others": others, "ho": ho, "glbs": glbs, "cyc": cyc, "hand_skin": hand_skin, "hand": (hand_V, hand_F)}


def cycles_render(sc, env, K, R, t, rng, with_hand=True, transparent=False):
    """Render a built scene with Blender Cycles (cycles_worker.py): same geometry, cameras and masks as the Embree
    path; materials from the GLBs, the scanned skin, HDRI-only lighting."""
    bw = _W["blender"]
    spec, arrays = cycles_spec(sc, env, K, R, t, rng, bw.tmp / f"t{bw.n + 1}", with_hand, transparent)
    return bw.render(spec, arrays)


def infinigen_render(sc, K, R, t, rng, ms, split, with_hand=True):
    """Render a built scene inside an Infinigen room (cycles_worker.py --room): the worker moves it rigidly onto a free
    tabletop (camera too, so `ms` stay valid), adds clutter and sets the exposure for a random hand luma. Raises
    RuntimeError("... NOPLACE ...") when the room has no place for it."""
    import cv2
    bw, cfg = _W["blender"], _W["cfg"]
    spec, arrays = cycles_spec(sc, None, K, R, t, rng, bw.tmp / f"t{bw.n + 1}", with_hand)
    ov = sc["ov"]
    vis = [ov[:: max(1, len(ov) // 30)]] + ([sc["hand"][0][::26]] if with_hand else [])
    vis_P = np.concatenate(vis)
    c = vis_P[:, :2].mean(0)
    keep = [(c[0], c[1], float(np.linalg.norm(vis_P[:, :2] - c, axis=1).max()) + 0.03)]
    for o in sc["others"]:
        oc = o[:, :2].mean(0)
        keep.append((oc[0], oc[1], float(np.ptp(o[:, :2], 0).max()) / 2 + 0.02))
    arm = [a[::7] for a in sc["ho"][1:]]
    arrays.update(place_P=np.concatenate([vis_P] + [o[:: max(1, len(o) // 15)] for o in sc["others"]]), vis_P=vis_P,
                  keep=np.array(keep, np.float64), arm_P=np.concatenate(arm) if arm else np.zeros((0, 3)))
    m = ms["hand_modal"] if with_hand else ms["obj_modal"]
    q = cv2.resize(m.astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA) > 0.5
    if q.sum() < 4:
        q = cv2.resize((ms["hand_modal"] | ms["obj_modal"]).astype(np.float32) if with_hand else
                       ms["obj_modal"].astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA) > 0.25
    if q.sum() >= 2:
        arrays["expo_mask"] = q
    lo, hi = cfg["luma"]
    cd = Path(cfg["clutter_dir"]) / split if cfg.get("clutter_dir") else None
    spec.update(tz=float(sc["table_z"]), luma=float(rng.uniform(lo, hi)), tries=cfg["place_tries"],
                clutter=str(cd) if cd is not None and cd.is_dir() else "", n_clutter=cfg["n_clutter"])
    return bw.render(spec, arrays, timeout=240)


def cycles_spec(sc, env, K, R, t, rng, tmp_prefix, with_hand=True, transparent=False):
    """The cycles_worker.py spec (meta, arrays) of a built scene; in-memory images go to <tmp_prefix>_<i>.png.
    env=None: no world (a scene that brings its own, e.g. an Infinigen room)."""
    import cv2
    assets = _W.get("assets")
    arrays = {"K": K, "R": R, "t": t}
    spec = {"W": W, "H": H, "seed": int(rng.integers(1 << 30)), "meshes": [], "glbs": [],
            "transparent": bool(transparent)}
    if env is not None:
        spec.update(hdri=env.path, yaw=float(env.yaw), strength=float(env.k))
    if with_hand and sc["hand_skin"] is not None:
        hs, uv, _ = sc["hand_skin"]
        hV, hF = sc["hand"]
        arrays.update(hand_V=hV, hand_F=hF, hand_UV=uv)
        spec["hand"] = hs
    for i, m in enumerate(sc["cyc"]):
        arrays[f"m{i}_V"], arrays[f"m{i}_F"] = m["V"], m["F"]
        d = {k: v for k, v in m.items() if k not in ("V", "F", "UV", "image")}
        if "UV" in m:
            arrays[f"m{i}_UV"] = m["UV"]
        if isinstance(m.get("image"), str):  # a texture file on disk (kept in Blender's image cache)
            d["image"] = m["image"]
        elif m.get("image") is not None:
            p = Path(f"{tmp_prefix}_{i}.png")
            cv2.imwrite(str(p), (np.clip(m["image"], 0, 1)[..., ::-1] * 255).astype(np.uint8))
            d["image"], d["image_tmp"] = str(p), True
        spec["meshes"].append(d)
    for uid, A, b in sc["glbs"]:
        spec["glbs"].append(assets.placement(uid, np.asarray(A, np.float64), np.asarray(b, np.float64)))
    return spec, arrays


def pick_camera(rng, sc, hand_V, ov, K, with_hand=True, tries=40, trunc=False):
    """Camera (R, t) with the pair in frame at DexYCB-like size; None if no try passes.
    trunc: aim off-centre so the hand runs out of the frame (30-90 % of its vertices inside)."""
    ctr = _W["cfg"].get("center", 0.0) if with_hand and not trunc else 0.0
    tgt = hand_V.mean(0) if ctr else sc["centre"]
    for _ in range(tries):
        D = rng.uniform(0.55, 1.25)
        el, az = np.deg2rad(rng.uniform(15, 70)), rng.uniform(0, 2 * np.pi)
        C = tgt + D * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        if C[2] < sc["table_z"] + 0.1:
            continue
        if with_hand and any(np.linalg.norm(a - C, axis=1).min() < 0.25 for a in sc["ho"][1:]):
            continue  # forearm / upper arm right in front of the lens
        if any(np.linalg.norm(o - C, axis=1).min() < 0.3 for o in sc["others"]):
            continue
        R0, _ = SR.look_at(C, tgt)
        k = 1.3 if trunc else 0.3
        off = (R0[0] * rng.uniform(-k, k) + R0[1] * rng.uniform(-k * 0.8, k * 0.8)) * D * 0.52
        R, t = SR.look_at(C, tgt + off, roll=rng.normal(0, 0.08))
        if trunc:
            if not (0.3 <= FB_inside(hand_V @ R.T + t, K) <= 0.9 and FB_inside(ov @ R.T + t, K) >= 0.2):
                continue
            return R, t
        pts = np.concatenate([hand_V, ov]) if with_hand else ov
        if FB_inside(pts @ R.T + t, K) < 0.97:
            continue
        if ctr:  # the hand near the image centre (downstream crops assume a centred hand)
            if FB_inside(hand_V @ R.T + t, K) < 1.0:
                continue
            hc = hand_V.mean(0) @ R.T + t
            u, v = (K @ hc)[:2] / hc[2]
            if abs(u - W / 2) > ctr * W / 2 or abs(v - H / 2) > ctr * H / 2:
                continue
        return R, t
    return None


def FB_inside(Vc, K):
    z = Vc[:, 2]
    uv = (Vc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return float(((z > 1e-2) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)).mean())


def masks(sc, hand_cam, hand_F, R, t, K, with_hand=True):
    """Visible / amodal masks on the rendered geometry (the GLB for the held object, not object_mesh.obj)."""
    from sight_of_hand.amodal import raycast
    gV, gF = sc["glb"]
    meshes = ([(hand_cam, hand_F)] if with_hand else [(None, np.zeros((0, 3), int))]) + [(gV @ R.T + t, gF)]
    for p in sc["parts"]:
        if p.name in ("arm", "other", "table"):
            meshes.append((p.V @ R.T + t, p.F))
    return raycast.render(meshes, K, H, W, {"hand": 0, "obj": 1} if with_hand else {"obj": 1})


def work(job):
    import cv2
    from PIL import Image
    clip, uid, split, rows = job
    cfg, mano, assets = _W["cfg"], _W["mano"], _W["assets"]
    t0 = time.time()
    if cfg.get("renderer") == "infinigen":  # a new room every room_clips clips
        bw = _W["blender"]
        bw.clips += 1
        if bw.clips % cfg["room_clips"] == 0:
            bw.restart()
    try:
        gk = None
        if cfg.get("grasps") == "gk":  # gk_<name>_k<grasp>: a GraspKit grasp, sim rollout (graspkit_clips.py)
            from scipy.spatial.transform import Rotation
            src = cfg["src"]
            gk = np.load(io.BytesIO(rd_s3(f"{src}/clips/{clip}.npz") if src.startswith("s3://")
                                    else open(f"{src}/clips/{clip}.npz", "rb").read()))
            h = {"rot": gk["rot"], "pose": gk["pose"], "trans": gk["trans"]}
            o = {"rot": Rotation.from_matrix(gk["obj_R"].astype(np.float64)).as_rotvec(), "trans": gk["obj_t"]}
            NF = len(gk["rot"])
        elif cfg.get("grasps") == "gxl":  # <size>_<uid>_t<grasp>: a GraspXL tabletop grasp (gxl_tabletop.py)
            import gxl_tabletop as GT
            size, _, g = clip.rsplit("_", 2)
            g = int(g[1:])
            z = np.load(io.BytesIO(GT.read_s3(GT.npz_key(split, size, uid))))
            if "hm" not in _W:
                _W["hm"] = GT.hands_mean(_W["cfg"]["mano_dir"])
            rot, pose, trans, NF = GT.tabletop_hand(z, g, _W["hm"])  # tabletop MANO convention -> this repo's
            h = {"rot": rot, "pose": pose, "trans": trans}
            o = {"rot": z["obj_rot"][g], "trans": z["obj_trans"][g]}
        else:
            md = np.load(io.BytesIO(FB.fetch(f"{FB.HF}/{clip}/metadata.npy")), allow_pickle=True).item()
            h = md["right_hand"]
            o = md[[k for k in md if k != "right_hand"][0]]
            NF = FB.NF
        obj_parts, V0, F0, ch = assets.get(uid)
        if ch > cfg["max_chamfer"]:
            raise RuntimeError(f"GLB does not match object_mesh.obj (chamfer {ch:.3f} of the diagonal)")
        Vh = mano(np.zeros(10), h["rot"][:NF].astype(np.float64), h["pose"][:NF].astype(np.float64),
                  h["trans"][:NF].astype(np.float64))
        Jh = np.einsum("jv,nvc->njc", mano.J_regressor, Vh)
        Ro = FB.rodrigues(o["rot"][:NF])
        to = np.asarray(o["trans"][:NF], np.float64)
        hF = np.asarray(mano.faces, np.int64)
        rng = np.random.default_rng(zlib.crc32(clip.encode()) + cfg["seed"])
        K = np.array([[FOC, 0, W / 2], [0, FOC, H / 2], [0, 0, 1.0]])
        dp = _W.setdefault("dpool", {}).setdefault(split, [])  # this worker's distractors: rotate one per clip, so a
        allu = _W["pool"][split]                                # clip costs about one extra download, not ten
        while len(dp) < cfg["dpool"]:
            dp.append(allu[int(rng.integers(len(allu)))])
        dp.pop(0)
        dp.append(allu[int(rng.integers(len(allu)))])
        pool = [u for u in dp if u != uid]

        def other(dup_p):
            """A distractor (parts, V, rest rotation, scale): another object, or a copy of the held one (look-alike)."""
            if rng.random() < dup_p:
                return obj_parts, V0, Ro[0], rng.uniform(0.8, 1.2), uid
            dup_uid = pool[int(rng.integers(len(pool)))]
            p, dv, _, dch = assets.get(dup_uid)
            if dch > cfg["max_chamfer"]:
                raise ValueError("bad distractor")
            return p, dv, np.eye(3) if cfg.get("grasps") == "gk" else None, 1.0, dup_uid  # gk GLBs: z-up, at rest

        def distractors(aug):
            n = int(rng.choice([0, 1, 2, 3, 4], p=[0.1, 0.25, 0.3, 0.2, 0.15]))
            out = []
            for _ in range(n):
                try:
                    out.append(other(0.0))
                except Exception:
                    pass
            if aug and rng.random() < cfg["p_dup"]:  # a look-alike: INSID3 prompts it now and then
                out.insert(0, other(1.0))
            return out

        def shoot(f, with_hand=True, need_vis=0.0, aug=True):
            for _ in range(4):
                ds = distractors(aug)
                # far: the hand pulled back --far-range (15-40 cm) from the object along the approach (DexYCB's first frames have
                # the hand entering, well away from anything); such frames are flagged and not for stage 1 / 2
                far = aug and with_hand and rng.random() < cfg["p_far"]
                dv = np.zeros(3)
                if far:
                    a = (Vh[f].mean(0) - (V0 @ Ro[f].T + to[f]).mean(0))[:2]
                    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-3 else rng.normal(0, 1, 2)
                    a = a / np.linalg.norm(a)
                    th = rng.normal(0, 0.4)
                    a = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ a
                    dv = np.array([*(a * rng.uniform(*cfg["far_range"])), rng.uniform(0.0, 0.12)])
                Vf, Jf = Vh[f] + dv, Jh[f] + dv
                if far:  # the hand not yet shaped to the grasp: the motion's first-frame pose at the same place
                    c0 = Vh[f].mean(0) - Vh[0].mean(0)
                    Vf, Jf = Vh[0] + c0 + dv, Jh[0] + c0 + dv
                    up = max(0.0, (V0 @ Ro[0].T + to[0])[:, 2].min() + 0.005 - Vf[:, 2].min())  # >= 5 mm over the table
                    Vf, Jf = Vf + [0, 0, up], Jf + [0, 0, up]
                sc = build_scene(rng, Vf, hF, Jf, obj_parts, Ro[f], to[f], V0, F0, Ro[0], to[0], ds,
                                 _W["hdris"], with_hand, obj_uid=uid)
                trunc = aug and with_hand and rng.random() < cfg["p_trunc"]
                cam = pick_camera(rng, sc, Vf, sc["ov"], K, with_hand, tries=80 if trunc else 40, trunc=trunc)
                if cam is None:
                    continue
                R, t = cam
                occ = False
                if aug and with_hand and rng.random() < cfg["p_occ"]:
                    for _ in range(6):
                        try:
                            o_ = other(0.25)
                            if add_occluder(sc, rng, -R.T @ t, Vf, *o_[:3], uid=o_[4]):
                                occ = True
                                break
                        except Exception:
                            pass
                flags = {"aug_trunc": bool(trunc), "aug_occluder": occ,
                         "aug_dup": bool(ds and ds[0][0] is obj_parts), "aug_far": bool(far),
                         "aug_far_m": float(np.linalg.norm(dv))}
                hv, ovc = Vf @ R.T + t, sc["ov"] @ R.T + t
                ms = masks(sc, hv, hF, R, t, K, with_hand)
                vis = {p: float(ms[f"{p}_modal"].sum() / max(ms[f"{p}_amodal"].sum(), 1)) for p in ("hand", "obj")
                       if f"{p}_amodal" in ms}
                if min(vis.values()) < need_vis or ms["obj_modal"].sum() < 30 or (with_hand and ms["hand_modal"].sum() < 30):
                    continue
                if cfg.get("renderer") == "infinigen":
                    try:
                        img = SR.degrade(infinigen_render(sc, K, R, t, rng, ms, split, with_hand), rng)
                    except RuntimeError as e:
                        if "NOPLACE" not in str(e):
                            raise
                        _W["noplace"] = _W.get("noplace", 0) + 1
                        continue
                    return img, ms, vis, R, t, hv, ovc, flags, Jf
                env = SR.Env(pick_hdri(rng), rng)
                if cfg.get("renderer") == "cycles":
                    img = SR.degrade(cycles_render(sc, env, K, R, t, rng, with_hand), rng)
                else:
                    img = SR.degrade(SR.render(sc["parts"], env, K, R, t, H, W, ss=cfg["ss"], rng=rng), rng)
                return img, ms, vis, R, t, hv, ovc, flags, Jf
            return None

        samples = []
        for r in rows.itertuples():
            f = int(r.frame)
            got = shoot(f)
            if got is None:
                continue
            img, ms, vis, R, t, hv, ovc, flags, Jf = got
            jv = Jf @ R.T + t
            lab = np.zeros((H, W), np.uint8)
            lab[ms["hand_modal"]] = 1
            lab[ms["obj_modal"]] = 2
            key = f"{clip}_f{f:02d}_s{len(samples)}"
            jb = io.BytesIO()
            Image.fromarray(img).save(jb, "JPEG", quality=int(rng.integers(80, 96)))
            nb = io.BytesIO()
            extra = {}
            if gk is not None:  # simulated contact forces on the object, camera frame, N (graspkit_clips.py LINKS order)
                extra = {"contact_force": (gk["force"][f] @ R.T).astype(np.float32), "contact_links": gk["force_links"],
                         "table_force": (gk["force_table"][f] @ R.T).astype(np.float32)}
            np.savez_compressed(nb, hand_v=hv.astype(np.float32), joints=jv.astype(np.float32),
                                obj_pose=np.c_[R @ Ro[f], R @ to[f] + t].astype(np.float32), obj_v=V0.astype(np.float32),
                                obj_f=F0.astype(np.int32), K=K, side="right", uid=uid, **extra)
            am = np.stack([ms["hand_amodal"], ms["obj_amodal"], ms["hand_modal"], ms["obj_modal"]], -1)
            row = {**make_row(key, uid, clip, f, split, r, hv, jv, ovc, K, am, img, ch), **flags}
            if gk is not None:
                fm = np.linalg.norm(gk["force"][f], axis=-1)
                row.update(hand_force_n=float(fm.sum()), n_contact_links=int((fm > 0.05).sum()),
                           lift_mm=float(getattr(r, "lift_mm", 0.0)))
            samples.append((row, {".jpg": jb.getvalue(), ".png": FB.png(lab), ".npz": nb.getvalue(),
                                  ".am.png": FB.png((am * 255).astype(np.uint8), "RGBA")}))
        refs = []
        for i in range(cfg["refs"] * 3):  # frame 0: the hand is still >= 60 mm away
            if len(refs) >= cfg["refs"]:
                break
            got = shoot(0, need_vis=0.9, aug=False)
            if got is None:
                continue
            img, ms = got[0], got[1]
            jb = io.BytesIO()
            Image.fromarray(img).save(jb, "JPEG", quality=92)
            rk = f"{clip}_r{len(refs)}"
            refs.append(({"key": rk, "cls": uid, "shot": len(refs), "clip": clip, "split": split},
                         {".jpg": jb.getvalue(), "_hand.png": FB.png((ms["hand_modal"] * 255).astype(np.uint8)),
                          "_obj.png": FB.png((ms["obj_modal"] * 255).astype(np.uint8))}))
        st = {"uid": uid, "clip": clip, "split": split, "n_samples": len(samples), "n_refs": len(refs),
              "glb_chamfer": ch, "t_total": time.time() - t0}
        return samples, refs, st
    except Exception as e:
        import traceback
        return None, None, {"uid": uid, "clip": clip, "split": split, "error": (repr(e) + traceback.format_exc()[-300:])[:600]}


def _box(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None

def make_row(key, uid, clip, f, split, r, hv, jv, ovc, K, am, img, ch):
    """One index row (shared by the render path and --recover, which rebuilds it from a shard sample).
    r: kind, min_sd_mm, pen_max_mm; am: H x W x 4 bool (amodal hand, amodal obj, visible hand, visible obj)."""
    ha, oa, hm, om = (am[..., i] for i in range(4))
    d = float(jv[0, 2])
    geo = G.frame_geometry(K, H, W, d)
    g = G.cam_to_grid(np.concatenate([hv, ovc]), d, geo["L_n"])
    return {"key": key, "uid": uid, "clip": clip, "seq": clip, "frame": f, "split": split, "kind": r.kind,
            "grasp_obj": uid, "side": "right", "min_sd_mm": float(r.min_sd_mm), "pen_max_mm": float(r.pen_max_mm),
            "contact": r.kind == "contact", "d": d, "S": geo["S"], "pad_x": geo["pad_x"], "pad_y": geo["pad_y"],
            "fx": geo["fx"], "fy": geo["fy"], "camera_angle_x": geo["camera_angle_x"], "L_n": geo["L_n"],
            "g_absmax": float(np.abs(g).max()), "contained": G.contained(g, 2.0 / 1024),
            "hand_inside_frac": FB_inside(hv, K), "obj_inside_frac": FB_inside(ovc, K),
            "hand_modal_px": int(hm.sum()), "obj_modal_px": int(om.sum()),
            "hand_visible_frac": float(hm.sum() / max(ha.sum(), 1)), "obj_visible_frac": float(om.sum() / max(oa.sum(), 1)),
            "obj_occluded_by_hand_frac": float((oa & hm).sum() / max(oa.sum(), 1)),
            "gt_box_hand": _box(ha), "gt_box_obj": _box(oa),
            "hand_px": float(np.ptp((hv @ K.T)[:, :2] / hv[:, 2:3], axis=0).max()),
            "rgb_mean": float(img.mean()), "glb_chamfer": ch}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="s3://xray-hands/train/m2_forehoi_v1", help="v1 set: its index picks the frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hdri", default="/workspace/hdri")
    ap.add_argument("--mano-dir", default="/workspace/data/mano/mano_v1_2/models")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--refs", type=int, default=5)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--max-chamfer", type=float, default=0.03)
    ap.add_argument("--dpool", type=int, default=24, help="distractor objects each worker keeps loaded")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-dup", type=float, default=0.3, help="frames with a copy of the held object as a distractor")
    ap.add_argument("--p-trunc", type=float, default=0.15, help="frames with the hand running out of the image")
    ap.add_argument("--center", type=float, default=0.0, help="> 0: aim at the hand, keep it whole and its centre "
                    "within this fraction of the half-image from the centre (no truncated hands)")
    ap.add_argument("--p-far", type=float, default=0.0, help="frames with the hand pulled --far-range back from the "
                    "object, in the motion's first-frame (open) pose: the head must find an object the hand is not touching")
    ap.add_argument("--far-range", default="0.15,0.4", help="far pull-back, metres (lo,hi)")
    ap.add_argument("--p-occ", type=float, default=0.25, help="frames with an object between the camera and the hand")
    ap.add_argument("--clips", default="", help="only these clips (comma-separated), for debugging")
    ap.add_argument("--split", default="", help="only clips of this split")
    ap.add_argument("--tag", default="", help="part tag for shards / parts (default p<part index>)")
    ap.add_argument("--clip-timeout", type=int, default=1200, help="stop waiting (and write what is done) after this")
    ap.add_argument("--renderer", default="embree", choices=["embree", "cycles", "infinigen"])
    ap.add_argument("--rooms", default="/workspace/rooms", help="Infinigen room .blend files (--renderer infinigen)")
    ap.add_argument("--room-clips", type=int, default=6, help="clips per room before a Blender moves to another")
    ap.add_argument("--clutter-dir", default="", help="<dir>/<split>/*.glb: Objaverse clutter for the rooms")
    ap.add_argument("--n-clutter", default="2,8")
    ap.add_argument("--luma", default="0.27,0.55", help="target mean luma (sRGB 0-1) of the visible hand, uniform")
    ap.add_argument("--place-tries", type=int, default=300)
    ap.add_argument("--grasps", default="forehoi", choices=["forehoi", "gxl", "gk"],
                    help="gxl: --src is a gxl_tabletop.py index (GraspXL tabletop grasps, contact-audited); gk: --src "
                    "is a graspkit_clips.py output (GraspKit sim grasps on TRELLIS objects, --gk-prep)")
    ap.add_argument("--gk-prep", default="/workspace/gkprep", help="graspkit_prep.py output: <name>/visual.glb")
    ap.add_argument("--keep", default="", help="objv_filter.py scores.parquet: only clips (and distractors) whose "
                    "object it keeps")
    ap.add_argument("--blender", default="blender", help="Blender executable (--renderer cycles)")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--device", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--hand-tex", default="/workspace/hand_tex", help="bake_hand_textures.py output")
    ap.add_argument("--uv-dir", default="/workspace/mano_uv", help="MANO_UV_{right,left}.obj")
    ap.add_argument("--glb-dir", default="/workspace/glb", help="GLB files on disk for Blender")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--recover", default="", help="tags (p0,p1) of a build that died before writing its parts: rebuild "
                    "them from the shard / refs tars it uploaded")
    a = ap.parse_args()
    if a.merge:
        return FB.merge(a.out)
    if a.recover:
        return recover(a)
    t0 = time.time()
    src = a.src.rstrip("/")
    idx = pd.read_parquet(io.BytesIO(rd_s3(f"{src}/index.parquet"))) if src.startswith("s3://") \
        else pd.read_parquet(f"{src}/index.parquet")
    if a.keep:
        sc_ = pd.read_parquet(io.BytesIO(rd_s3(a.keep))) if a.keep.startswith("s3://") else pd.read_parquet(a.keep)
        n0 = idx["clip"].nunique()
        idx = idx[idx.uid.isin(set(sc_[sc_.keep].uid))]
        print(f"--keep: {idx['clip'].nunique()} of {n0} clips", flush=True)
    if a.grasps == "gk":
        clip_of = {u: "gk" for u in idx.uid.unique()}
    elif a.grasps == "gxl":  # uid -> (split, size) of its npz
        clip_of = {u: (g.split.iloc[0], g["size"].iloc[0]) for u, g in idx.groupby("uid")}
    else:
        clip_of = idx.groupby("uid").clip.first().to_dict()
    pool = {s: sorted(g.uid.unique()) for s, g in idx.groupby("split")}
    cols = ["frame", "kind", "min_sd_mm", "pen_max_mm"] + (["lift_mm"] if "lift_mm" in idx else [])
    jobs = [(c, g.uid.iloc[0], g.split.iloc[0], g[cols])
            for c, g in idx.groupby("clip", sort=True)]
    pi, pn = map(int, a.part.split("/"))
    if a.split:
        jobs = [j for j in jobs if j[2] == a.split]
    jobs = jobs[pi::pn]
    if a.clips:
        jobs = [j for j in jobs if j[0] in set(a.clips.split(","))]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"part {a.part}: {len(jobs)} clips, {sum(len(j[3]) for j in jobs)} images", flush=True)
    paths = {} if a.grasps == "gk" else obj_paths()
    cfg = {"center": a.center, "p_far": a.p_far, "far_range": tuple(float(v) for v in a.far_range.split(",")), "p_dup": a.p_dup, "p_trunc": a.p_trunc, "p_occ": a.p_occ, "dpool": a.dpool, "refs": a.refs, "ss": a.ss, "max_chamfer": a.max_chamfer, "seed": a.seed, "hdri": a.hdri,
           "renderer": a.renderer, "blender": a.blender, "samples": a.samples, "device": a.device,
           "hand_tex": a.hand_tex, "uv_dir": a.uv_dir, "glb_dir": a.glb_dir, "rooms": a.rooms,
           "room_clips": a.room_clips, "clutter_dir": a.clutter_dir, "n_clutter": a.n_clutter,
           "luma": tuple(map(float, a.luma.split(","))), "place_tries": a.place_tries, "grasps": a.grasps,
           "mano_dir": a.mano_dir, "src": src, "gk_prep": a.gk_prep}
    if a.renderer in ("cycles", "infinigen"):
        Path(a.glb_dir).mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"p{pi}"
    store = FB.Store(a.out, tag)
    rows, refrows, stats = [], [], []
    # maxtasksperchild: a fresh worker every 40 clips keeps the asset cache and heap in check (v2's first run filled 64
    # GB, a worker died and imap waited forever); the timeout writes what is done if that happens anyway
    with get_context("spawn").Pool(a.workers, initializer=_winit, initargs=(a.mano_dir, cfg, paths, clip_of, pool),
                                   maxtasksperchild=40) as P:
        it = P.imap_unordered(work, jobs, chunksize=1)
        for n in range(1, len(jobs) + 1):
            try:
                samples, refs, st = it.next(timeout=a.clip_timeout)
            except Exception as e:  # multiprocessing.TimeoutError
                print(f"[stall] no clip finished in {a.clip_timeout}s ({e!r}); writing the {n - 1} done", flush=True)
                break
            stats.append(st)
            if samples is None:
                print(f"[error] {st}", flush=True)
                continue
            for row, blobs in samples:
                rows.append({**row, "shard": store.add(row["split"], row["key"], blobs)})
            for row, blobs in refs:
                refrows.append({**row, "tar": store.add(f"refs_{row['split']}", f"refs/{row['key']}", blobs)})
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"{n}/{len(jobs)} clips, {len(rows)} images, {len(refrows)} refs, "
                      f"{sum('error' in s for s in stats)} errors, {el:.0f}s, ETA {(len(jobs) - n) * el / n / 60:.0f} min",
                      flush=True)
    store.finish()
    FB.write_table(a.out, f"parts/index_{tag}.parquet", pd.DataFrame(rows))
    FB.write_table(a.out, f"parts/refs_{tag}.parquet", pd.DataFrame(refrows))
    FB.write_table(a.out, f"parts/clips_{tag}.parquet", pd.DataFrame(stats))
    err = sum("error" in s for s in stats)
    print(f"done: {len(rows)} images from {len(jobs)} clips, {err} errors, {time.time() - t0:.0f}s", flush=True)
    if err > max(10, 0.03 * len(jobs)):
        raise SystemExit(f"{err} clips failed")


Rw = namedtuple("Rw", "kind min_sd_mm pen_max_mm")  # the v1 index's per-frame audit, as work() gets it


def _recover_tar(args):
    """Index rows (or refs rows) of one uploaded tar."""
    import tarfile
    from PIL import Image
    out, rel, v1 = args
    bk, pre = out[5:].split("/", 1)
    import boto3
    body = boto3.client("s3").get_object(Bucket=bk, Key=f"{pre.rstrip('/')}/{rel}")["Body"]
    name = Path(rel).name
    groups = {}
    with tarfile.open(fileobj=body, mode="r|") as tf:
        for m in tf:
            f = tf.extractfile(m)
            if f is None:
                continue
            base = m.name.split("/")[-1]
            k, ext = (base.split("_hand.png")[0], "_hand.png") if base.endswith("_hand.png") else \
                (base.split("_obj.png")[0], "_obj.png") if base.endswith("_obj.png") else \
                (base[:-7], ".am.png") if base.endswith(".am.png") else (base.rsplit(".", 1)[0], "." + base.rsplit(".", 1)[1])
            groups.setdefault(k, {})[ext] = f.read()
    rows = []
    for k, b in groups.items():
        if name.startswith("refs_"):
            clip, i = k.rsplit("_r", 1)
            rows.append({"key": k, "cls": None, "shot": int(i), "clip": clip, "split": name.split("_")[1], "tar": name})
            continue
        z = np.load(io.BytesIO(b[".npz"]), allow_pickle=False)
        clip, f = k.rsplit("_f", 1)[0], int(k.rsplit("_f", 1)[1].split("_s")[0])
        r = v1.get((clip, f))
        if r is None:
            continue
        pose = z["obj_pose"].astype(np.float64)
        ovc = z["obj_v"].astype(np.float64) @ pose[:, :3].T + pose[:, 3]
        am = np.asarray(Image.open(io.BytesIO(b[".am.png"]))) > 127
        img = np.asarray(Image.open(io.BytesIO(b[".jpg"])).convert("RGB"))
        row = make_row(k, str(z["uid"]), clip, f, name.split("_")[0], r, z["hand_v"].astype(np.float64),
                       z["joints"].astype(np.float64), ovc, z["K"], am, img, float("nan"))
        rows.append({**row, "shard": name})
    return rows


def recover(a):
    """Rebuild parts/{index,refs,clips}_<tag>.parquet from the tars a dead build uploaded (its open shards are lost)."""
    import boto3
    src = a.src.rstrip("/")
    idx = pd.read_parquet(io.BytesIO(rd_s3(f"{src}/index.parquet")))
    v1 = {(c, int(f)): Rw(k, s, p) for c, f, k, s, p in idx[["clip", "frame", "kind", "min_sd_mm", "pen_max_mm"]].itertuples(index=False)}
    uid_of = idx.groupby("clip").uid.first().to_dict()
    bk, pre = a.out[5:].split("/", 1)
    s3 = boto3.client("s3")
    for tag in a.recover.split(","):
        rels = []
        for sub in ("shards", "refs"):
            for o in s3.get_paginator("list_objects_v2").paginate(Bucket=bk, Prefix=f"{pre.rstrip('/')}/{sub}/"):
                rels += [f"{sub}/{Path(x['Key']).name}" for x in o.get("Contents", []) if f"_{tag}_" in Path(x["Key"]).name]
        print(f"{tag}: {len(rels)} tars", flush=True)
        with get_context("spawn").Pool(min(a.workers, len(rels))) as P:
            got = P.map(_recover_tar, [(a.out, r, v1) for r in rels], chunksize=1)
        rows = [x for rel, g in zip(rels, got) if rel.startswith("shards") for x in g]
        refrows = [x for rel, g in zip(rels, got) if rel.startswith("refs") for x in g]
        for x in refrows:
            x["cls"] = uid_of[x["clip"]]
        ix, rf = pd.DataFrame(rows), pd.DataFrame(refrows)
        st = ix.groupby(["clip", "uid", "split"]).size().rename("n_samples").reset_index()
        st["n_refs"] = st["clip"].map(rf.groupby("clip").size()).fillna(0).astype(int)
        st["recovered"] = True
        FB.write_table(a.out, f"parts/index_{tag}.parquet", ix)
        FB.write_table(a.out, f"parts/refs_{tag}.parquet", rf[["key", "cls", "shot", "clip", "split", "tar"]])
        FB.write_table(a.out, f"parts/clips_{tag}.parquet", st)
        print(f"{tag}: {len(ix)} images ({ix['clip'].nunique()} clips), {len(rf)} refs", flush=True)


if __name__ == "__main__":
    main()
