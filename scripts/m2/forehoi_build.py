"""M2 v0 training set from ForeHOI's GraspXL renders (YuantaoChen/ForeHOI on Hugging Face), in the B0 sample layout
(scripts/b0/build_b0_dataset.py), so encode_b0.py / train_pair.py / train_b0.py run unchanged. CPU.

Source (checked on one clip, M2 v0 plan Step 1): graspxl_renders/large_<uid>_<k>/ holds data.tar (40 views x the
first 20 frames of the 155-frame GraspXL motion: <clip>/view_<v>/<fff>.{rgb,hand_mask,obj_mask}.webp + .meta.json with
camera_pose (Blender camera-to-world, OpenGL axes), camera_angle_x, obj_pose, 512 x 512), metadata.npy (the GraspXL
grasp dict: right_hand trans/rot/pose(45), <uid> trans/rot, all 155 frames) and object_mesh.obj (the GraspXL object,
metres, object frame). Conventions, by reprojection against the released masks (object IoU 0.94, hand 0.87; the
hand misses are a 1-px ring of hand label around the object outline in ForeHOI's hand_mask, not geometry):
  render world = A @ GraspXL world, A = Rx(+90 deg) = [[1,0,0],[0,0,-1],[0,1,0]]
  hand  = MANO right, betas 0, flat_hand_mean False (mano_dataset_N), verts = MANO(rot, pose) + trans
  object = R(rot) v + trans (GraspXL); obj_pose in meta.json = A R A^T, A t (same thing in render world)
  camera: OpenCV R = (c2w[:3,:3] diag(1,-1,-1))^T, t = -R c2w[:3,3]; K = f, f, 256, 256, f = 256 / tan(cax / 2)

Selection
  objects  one clip per object (seeded), ForeHOI has 5,013 objects (all GraspXL "large"). Split by object with the
           GraspXL subset's hash (scripts/m2/graspxl_subset.py): b = md5(uid) % 1000; b >= 990 test (E4, never
           written), 940 <= b < 990 val (5%), else train.
  frames   hoiaudit penetration metrics per rendered frame (0-19): contact = min signed distance <= --gap-mm (2) and
           max penetration <= --pen-mm (1) (the clean rule); approach = min_sd in (gap, --approach-mm (60)], as B0.
  images   --per-clip (10) (view, frame) images: about --approach-frac (0.3) approach, the rest contact frames spread
           over the hand-occlusion bins 0-10 / 10-30 / 30-60 / >60 % (occlusion from a 128 px ray cast of up to
           --candidates views), distinct views first.
  refs     INSID3 references (the object rendered by itself): views of frame 0, where the hand is still far away,
           whose object and hand are fully visible and untruncated; --refs (5) per clip, never a training image.

Per image (shard tar, B0 names): <key>.jpg (the render, black background), <key>.png (label: 1 hand, 2 object, from
ForeHOI's masks; the matte), <key>.npz (hand_v (778,3), joints (16,3), obj_pose (3,4), obj_v, obj_f, K, side, uid),
<key>.am.png (RGBA: amodal hand, amodal object, visible hand, visible object; ray cast, sight_of_hand.amodal.raycast).
Refs: refs/<clip>_r<i>.jpg, _hand.png, _obj.png (ray-cast visible masks) in refs_<part>.tar.
index.parquet: B0's columns (d, S, pad, camera_angle_x, L_n, contained, inside fractions, modal px) + uid, clip,
view, frame, kind, min_sd_mm, pen_max_mm, hand/object visible fractions, gt boxes.

    python forehoi_build.py --out s3://xray-hands/train/m2_forehoi_v1 --part 0/4 --workers 30
    python forehoi_build.py --out s3://xray-hands/train/m2_forehoi_v1 --merge          (after every part)
    python forehoi_build.py --out /tmp/fh --limit 4 --workers 4                          (smoke test)
"""
import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import urllib.request
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sight_of_hand.b0 import geometry as G  # noqa: E402

REPO = "YuantaoChen/ForeHOI"
HF = f"https://huggingface.co/datasets/{REPO}/resolve/main/graspxl_renders"
A = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
H = W = 512
NF = 20
NV = 40
OCC_BINS = (0.1, 0.3, 0.6)
PER_SHARD = 2000
_W = {}


def bucket(uid):
    return int(hashlib.md5(uid.encode()).hexdigest()[:8], 16) % 1000


def split_of(uid):
    b = bucket(uid)
    return "test" if b >= 990 else "val" if b >= 940 else "train"


def fetch(url, tries=8):
    tok = os.environ.get("HF_TOKEN")
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"} if tok else {})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:
            if t == tries - 1:
                raise
            if "404" in str(e):
                raise
            time.sleep(min(120, 3 * 2 ** t))


def list_clips():
    d = json.loads(fetch(f"https://huggingface.co/api/datasets/{REPO}"))
    files = {}
    for s in d["siblings"]:
        p = s["rfilename"].split("/")
        if len(p) == 3 and p[0] == "graspxl_renders":
            files.setdefault(p[1], set()).add(p[2])
    return sorted(c for c, f in files.items() if {"data.tar", "metadata.npy", "object_mesh.obj"} <= f)


def pick_clips(clips, seed=0):
    by = {}
    for c in clips:
        size, uid, k = c.rsplit("_", 2)
        by.setdefault(uid, []).append(c)
    out = []
    for uid in sorted(by):
        cs = sorted(by[uid])
        h = int(hashlib.md5(f"{seed}/{uid}".encode()).hexdigest()[:8], 16)
        out.append((uid, cs[h % len(cs)], split_of(uid)))
    return out


# ------------------------------------------------------------------------------------------------------- worker
def _winit(mano_dir, cfg):
    from hoiaudit.sources import common
    from hoiaudit import metrics as M
    common.MANO_DIR = Path(mano_dir)
    m = common.mano("right", False)
    _W.update(mano=m, hs=M.HandSurface(np.asarray(m.faces)), cfg=cfg)


def rodrigues(aa):
    try:
        from hoiaudit.sources.common import aa_to_R
    except ImportError:  # local development without sight-of-hand-eval (mano_np.py)
        from mano_np import _rod as aa_to_R
    return aa_to_R(np.asarray(aa, np.float64))


def cam_of(meta):
    c2w = np.asarray(meta["camera_pose"], np.float64)
    Rc = c2w[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    R = Rc.T
    t = -R @ c2w[:3, 3]
    f = meta["width"] / 2 / np.tan(meta["camera_angle_x"] / 2)
    K = np.array([[f, 0, meta["width"] / 2], [0, f, meta["height"] / 2], [0, 0, 1.0]])
    return K, R, t


def proj_box(V, K):
    uv = (V @ K.T)[:, :2] / V[:, 2:3]
    x0, y0 = np.clip(uv.min(0), 0, [W, H])
    x1, y1 = np.clip(uv.max(0), 0, [W, H])
    return [float(x0), float(y0), float(x1), float(y1)] if x1 - x0 > 1 and y1 - y0 > 1 else None


def inside_frac(V, K):
    z = V[:, 2]
    uv = (V @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return float(((z > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)).mean())


def png(arr, mode=None):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(arr, mode).save(b, "PNG")
    return b.getvalue()


def occ_bin(hvis):
    occ = 1 - hvis
    return int(np.searchsorted(OCC_BINS, occ, side="right"))


def work(job):
    """One clip -> (samples, refs, stats) or (None, None, error)."""
    import trimesh
    from PIL import Image
    from hoiaudit import metrics as M
    from sight_of_hand.amodal import raycast
    uid, clip, split = job
    cfg, mano = _W["cfg"], _W["mano"]
    t0 = time.time()
    try:
        md = np.load(io.BytesIO(fetch(f"{HF}/{clip}/metadata.npy")), allow_pickle=True).item()
        om = trimesh.load(io.BytesIO(fetch(f"{HF}/{clip}/object_mesh.obj")), file_type="obj", process=False,
                          force="mesh")
        V0, F0 = np.asarray(om.vertices, np.float64), np.asarray(om.faces, np.int64)
        raw = fetch(f"{HF}/{clip}/data.tar")
        t_dl = time.time() - t0
        files = {}
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            for m in tf:
                if m.isfile():
                    files[m.name.split("/", 1)[1]] = tf.extractfile(m).read()  # view_<v>/<fff>.<type>.<ext>
        del raw
        h = md["right_hand"]
        o = md[[k for k in md if k != "right_hand"][0]]
        Vh = mano(np.zeros(10), h["rot"][:NF].astype(np.float64), h["pose"][:NF].astype(np.float64),
                  h["trans"][:NF].astype(np.float64))  # (NF,778,3) GraspXL world
        Jh = np.einsum("jv,nvc->njc", mano.J_regressor, Vh)
        Ro = rodrigues(o["rot"][:NF])
        to = np.asarray(o["trans"][:NF], np.float64)
        # penetration audit per rendered frame (hand in the object frame, mm)
        hand_obj = np.einsum("nij,nvi->nvj", Ro, Vh - to[:, None]) * 1000.0
        pm = M.penetration_metrics(_W["hs"], hand_obj, [M.Part(V0 * 1000.0, F0)], None)
        min_sd, pen = pm["min_sd_mm"], pm["pen_max_mm"]
        # the audit clips signed distance at +30 mm: beyond it, the unsigned distance to 20K object surface samples
        from scipy.spatial import cKDTree
        far = min_sd >= M.PAD_MM - 1e-6
        if far.any():
            tree = cKDTree(trimesh.sample.sample_surface(om, 20000, seed=0)[0] * 1000.0)
            for f in np.nonzero(far)[0]:
                min_sd[f] = max(min_sd[f], float(tree.query(hand_obj[f])[0].min()))
        contact = [f for f in range(NF) if min_sd[f] <= cfg["gap_mm"] and pen[f] <= cfg["pen_mm"]]
        approach = [f for f in range(NF) if cfg["gap_mm"] < min_sd[f] <= cfg["approach_mm"] and pen[f] <= cfg["pen_mm"]]
        rng = np.random.default_rng(bucket(uid) * 7919 + 1)

        def world(f):
            return (Vh[f] @ A.T, (V0 @ Ro[f].T + to[f]) @ A.T, Jh[f] @ A.T)

        def meta(v, f):
            return json.loads(files[f"view_{v}/{f:03d}.meta.json"])

        def cast(v, f, scale=1):
            K, R, t = cam_of(meta(v, f))
            hv, ov, _ = world(f)
            Kc = K.copy()
            Kc[:2] /= scale
            ms = raycast.render([(hv @ R.T + t, mano.faces), (ov @ R.T + t, F0)], Kc, H // scale, W // scale,
                                {"hand": 0, "obj": 1})
            return ms

        def vis(ms, p):
            a = ms[f"{p}_amodal"].sum()
            return float(ms[f"{p}_modal"].sum() / a) if a else 0.0

        # candidates: (view, frame), contact and approach
        cand = [(v, f) for f in contact + approach for v in range(NV)]
        rng.shuffle(cand)
        cand = cand[:cfg["candidates"]]
        scored = []
        for v, f in cand:
            ms = cast(v, f, 4)
            if ms["hand_modal"].sum() == 0 or ms["obj_modal"].sum() == 0:
                continue
            scored.append((v, f, f in contact, vis(ms, "hand")))
        n_app = int(round(cfg["per_clip"] * cfg["approach_frac"])) if approach else 0
        chosen, used_views = [], set()

        def take(pool, n):
            pool = sorted(pool, key=lambda x: (x[0] in used_views, rng.random()))
            for x in pool[:n]:
                chosen.append(x)
                used_views.add(x[0])
                scored.remove(x)

        take([x for x in scored if not x[2]], n_app)
        n_con = cfg["per_clip"] - len(chosen)
        bins = {b: [x for x in scored if x[2] and occ_bin(x[3]) == b] for b in range(4)}
        while n_con > 0 and any(bins.values()):  # round-robin over occlusion bins, rarest (highest) first
            for b in (3, 2, 1, 0):
                if n_con and bins[b]:
                    x = sorted(bins[b], key=lambda x: (x[0] in used_views, rng.random()))[0]
                    bins[b].remove(x)
                    chosen.append(x)
                    used_views.add(x[0])
                    scored.remove(x)
                    n_con -= 1
        if len(chosen) < cfg["per_clip"]:  # few contact frames: top up with approach
            take([x for x in scored if not x[2]], cfg["per_clip"] - len(chosen))
        samples = []
        for v, f, is_contact, _ in chosen:
            mt = meta(v, f)
            K, R, t = cam_of(mt)
            hw, ow, jw = world(f)
            hv, ov, jv = hw @ R.T + t, ow @ R.T + t, jw @ R.T + t
            ms = raycast.render([(hv, mano.faces), (ov, F0)], K, H, W, {"hand": 0, "obj": 1})
            rgb = Image.open(io.BytesIO(files[f"view_{v}/{f:03d}.rgb.webp"])).convert("RGB")
            hm = np.asarray(Image.open(io.BytesIO(files[f"view_{v}/{f:03d}.hand_mask.webp"])).convert("L")) > 127
            omk = np.asarray(Image.open(io.BytesIO(files[f"view_{v}/{f:03d}.obj_mask.webp"])).convert("L")) > 127
            lab = np.zeros((H, W), np.uint8)
            lab[hm] = 1
            lab[omk] = 2
            d = float(jv[0, 2])
            geo = G.frame_geometry(K, H, W, d)
            g = G.cam_to_grid(np.concatenate([hv, ov]), d, geo["L_n"])
            Rcam = R @ A @ Ro[f]
            tcam = R @ (A @ to[f]) + t
            key = f"{clip}_v{v:02d}_f{f:02d}"
            jb = io.BytesIO()
            rgb.save(jb, "JPEG", quality=95)
            nb = io.BytesIO()
            np.savez_compressed(nb, hand_v=hv.astype(np.float32), joints=jv.astype(np.float32),
                                obj_pose=np.c_[Rcam, tcam].astype(np.float32), obj_v=V0.astype(np.float32),
                                obj_f=F0.astype(np.int32), K=K, side="right", uid=uid)
            am = np.stack([ms["hand_amodal"], ms["obj_amodal"], ms["hand_modal"], ms["obj_modal"]], -1)
            row = {"key": key, "uid": uid, "clip": clip, "seq": clip, "view": v, "frame": f, "split": split,
                   "kind": "contact" if is_contact else "approach", "grasp_obj": uid, "side": "right",
                   "min_sd_mm": float(min_sd[f]), "pen_max_mm": float(pen[f]), "contact": bool(is_contact),
                   "d": d, "S": geo["S"], "pad_x": geo["pad_x"], "pad_y": geo["pad_y"], "fx": geo["fx"],
                   "fy": geo["fy"], "camera_angle_x": geo["camera_angle_x"], "L_n": geo["L_n"],
                   "g_absmax": float(np.abs(g).max()), "contained": G.contained(g, 2.0 / 1024),
                   "hand_inside_frac": inside_frac(hv, K), "obj_inside_frac": inside_frac(ov, K),
                   "hand_modal_px": int(hm.sum()), "obj_modal_px": int(omk.sum()),
                   "hand_visible_frac": vis(ms, "hand"), "obj_visible_frac": vis(ms, "obj"),
                   "obj_occluded_by_hand_frac": float((ms["obj_amodal"] & ms["hand_modal"]).sum()
                                                      / max(ms["obj_amodal"].sum(), 1)),
                   "gt_box_hand": proj_box(hv, K), "gt_box_obj": proj_box(ov, K),
                   "hand_px": float(np.ptp((hv @ K.T)[:, :2] / hv[:, 2:3], axis=0).max()),
                   "rgb_mean": float(np.asarray(rgb).mean())}
            samples.append((row, {".jpg": jb.getvalue(), ".png": png(lab), ".npz": nb.getvalue(),
                                  ".am.png": png((am * 255).astype(np.uint8), "RGBA")}))
        # references: frame 0, object and hand fully visible, nothing truncated
        refs = []
        f0 = 0
        if min_sd[f0] > cfg["approach_mm"]:  # hand still far: the object is "rendered by itself" in its region
            for v in rng.permutation(NV):
                if len(refs) >= cfg["refs"]:
                    break
                lo = cast(int(v), f0, 4)  # screen at 128 px, ray cast at full resolution only when it passes
                if vis(lo, "obj") < 0.95 or vis(lo, "hand") < 0.95 or lo["obj_modal"].sum() < 25:
                    continue
                ms = cast(int(v), f0)
                st = raycast.stats(ms)
                if (vis(ms, "obj") < 0.98 or vis(ms, "hand") < 0.98 or st.get("hand_truncated") or st.get("obj_truncated")
                        or ms["obj_modal"].sum() < 400):
                    continue
                rgb = Image.open(io.BytesIO(files[f"view_{int(v)}/{f0:03d}.rgb.webp"])).convert("RGB")
                jb = io.BytesIO()
                rgb.save(jb, "JPEG", quality=95)
                rk = f"{clip}_r{len(refs)}"
                refs.append(({"key": rk, "cls": uid, "shot": len(refs), "clip": clip, "view": int(v), "split": split},
                             {".jpg": jb.getvalue(), "_hand.png": png((ms["hand_modal"] * 255).astype(np.uint8)),
                              "_obj.png": png((ms["obj_modal"] * 255).astype(np.uint8))}))
        st = {"uid": uid, "clip": clip, "split": split, "n_contact_frames": len(contact),
              "n_approach_frames": len(approach), "n_samples": len(samples), "n_refs": len(refs),
              "first_contact": int(contact[0]) if contact else -1, "pen_max_rendered": float(pen.max()),
              "t_download": t_dl, "t_total": time.time() - t0}
        return samples, refs, st
    except Exception as e:
        return None, None, {"uid": uid, "clip": clip, "split": split, "error": repr(e)[:300]}


# ------------------------------------------------------------------------------------------------------- writer
class Store:
    def __init__(self, out, tag):
        self.out, self.tag, self.w, self.local = out, tag, {}, Path("/tmp/fh_shards")
        self.local.mkdir(parents=True, exist_ok=True)
        if not out.startswith("s3://"):
            Path(out, "shards").mkdir(parents=True, exist_ok=True)

    def put(self, rel, path):
        if self.out.startswith("s3://"):
            import boto3
            bk, pre = self.out[5:].split("/", 1)
            boto3.client("s3").upload_file(str(path), bk, f"{pre.rstrip('/')}/{rel}")
            Path(path).unlink()
        else:
            Path(self.out, rel).parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, Path(self.out, rel))

    def writer(self, split, limit=PER_SHARD):
        w = self.w.get(split)
        if w is None or w["n"] >= limit:
            if w is not None:
                self.close(w)
            k = 0 if w is None else w["k"] + 1
            name = f"{split}_{self.tag}_{k:03d}.tar"
            w = {"name": name, "k": k, "n": 0, "path": self.local / name}
            w["tar"] = tarfile.open(w["path"], "w")
            self.w[split] = w
        return w

    def close(self, w):
        w["tar"].close()
        self.put(f"{'refs' if w['name'].startswith('refs') else 'shards'}/{w['name']}", w["path"])

    def add(self, split, key, blobs):
        w = self.writer(split)
        for ext, data in blobs.items():
            ti = tarfile.TarInfo(key + ext)
            ti.size = len(data)
            w["tar"].addfile(ti, io.BytesIO(data))
        w["n"] += 1
        return w["name"]

    def finish(self):
        for w in self.w.values():
            self.close(w)


def write_table(out, rel, df):
    b = io.BytesIO()
    df.to_parquet(b)
    if out.startswith("s3://"):
        import boto3
        bk, pre = out[5:].split("/", 1)
        boto3.client("s3").put_object(Bucket=bk, Key=f"{pre.rstrip('/')}/{rel}", Body=b.getvalue())
    else:
        p = Path(out, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b.getvalue())


def read_tables(out, pattern):
    if out.startswith("s3://"):
        import boto3
        bk, pre = out[5:].split("/", 1)
        s3 = boto3.client("s3")
        ks = [o["Key"] for o in s3.list_objects_v2(Bucket=bk, Prefix=f"{pre.rstrip('/')}/parts/")["Contents"]
              if Path(o["Key"]).name.startswith(pattern)]
        return pd.concat([pd.read_parquet(io.BytesIO(s3.get_object(Bucket=bk, Key=k)["Body"].read())) for k in ks])
    return pd.concat([pd.read_parquet(p) for p in sorted(Path(out, "parts").glob(f"{pattern}*.parquet"))])


def merge(out):
    idx, refs, st = read_tables(out, "index_"), read_tables(out, "refs_"), read_tables(out, "clips_")
    write_table(out, "index.parquet", idx.reset_index(drop=True))
    write_table(out, "refs.parquet", refs.reset_index(drop=True))
    write_table(out, "clips.parquet", st.reset_index(drop=True))
    occ = pd.cut(1 - idx.hand_visible_frac, [-1, 0.1, 0.3, 0.6, 2], labels=["0-10", "10-30", "30-60", ">60"])
    summ = {"images": int(len(idx)), "by_split_kind": {f"{a}/{b}": int(n) for (a, b), n in
                                                        idx.groupby(["split", "kind"]).size().items()},
            "objects": idx.groupby("split").uid.nunique().to_dict(), "refs": int(len(refs)),
            "ref_objects": int(refs.cls.nunique()),
            "hand_occlusion_bins": occ.value_counts(normalize=True).round(3).to_dict(),
            "clips": int(len(st)), "clip_errors": int(st.error.notna().sum()) if "error" in st else 0,
            "clips_without_samples": int((st.get("n_samples", pd.Series(dtype=float)).fillna(0) == 0).sum()),
            "contained": float(idx.contained.mean()), "hand_inside_ge_0.5": float((idx.hand_inside_frac >= .5).mean()),
            "d_m": idx.d.describe().round(3).to_dict(), "hand_px": idx.hand_px.describe().round(1).to_dict(),
            "min_sd_mm_contact": idx[idx.kind == "contact"].min_sd_mm.describe().round(2).to_dict()}
    b = json.dumps(summ, indent=1, default=str)
    print(b)
    if out.startswith("s3://"):
        import boto3
        bk, pre = out[5:].split("/", 1)
        boto3.client("s3").put_object(Bucket=bk, Key=f"{pre.rstrip('/')}/summary.json", Body=b.encode())
    else:
        Path(out, "summary.json").write_text(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mano-dir", default="/workspace/data/mano/mano_v1_2/models")
    ap.add_argument("--part", default="0/1", help="i/n: this pod's objects (round-robin)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per-clip", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=64)
    ap.add_argument("--refs", type=int, default=5)
    ap.add_argument("--gap-mm", type=float, default=2.0)
    ap.add_argument("--pen-mm", type=float, default=1.0)
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--approach-frac", type=float, default=0.3)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge(a.out)
    t0 = time.time()
    jobs = [j for j in pick_clips(list_clips()) if j[2] != "test"]
    pi, pn = map(int, a.part.split("/"))
    jobs = jobs[pi::pn]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"part {a.part}: {len(jobs)} clips ({pd.Series([j[2] for j in jobs]).value_counts().to_dict()})", flush=True)
    cfg = {k: getattr(a, k) for k in ("per_clip", "candidates", "refs", "gap_mm", "pen_mm", "approach_mm",
                                      "approach_frac")}
    store = Store(a.out, f"p{pi}")
    rows, refrows, stats = [], [], []
    pool = get_context("spawn").Pool(a.workers, initializer=_winit, initargs=(a.mano_dir, cfg))
    for n, (samples, refs, st) in enumerate(pool.imap_unordered(work, jobs, chunksize=1), 1):
        stats.append(st)
        if samples is None:
            print(f"[error] {st}", flush=True)
            continue
        for row, blobs in samples:
            rows.append({**row, "shard": store.add(row["split"], row["key"], blobs)})
        for row, blobs in refs:
            refrows.append({**row, "tar": store.add(f"refs_{row['split']}", f"refs/{row['key']}", blobs)})
        if n % 50 == 0 or n == len(jobs):
            el = time.time() - t0
            print(f"{n}/{len(jobs)} clips, {len(rows)} images, {len(refrows)} refs, "
                  f"{sum('error' in s for s in stats)} errors, {el:.0f}s, ETA {(len(jobs) - n) * el / n / 60:.0f} min",
                  flush=True)
    pool.close()
    store.finish()
    write_table(a.out, f"parts/index_p{pi}.parquet", pd.DataFrame(rows))
    write_table(a.out, f"parts/refs_p{pi}.parquet", pd.DataFrame(refrows))
    write_table(a.out, f"parts/clips_p{pi}.parquet", pd.DataFrame(stats))
    err = sum("error" in s for s in stats)
    print(f"done: {len(rows)} images from {len(jobs)} clips, {err} errors, {time.time() - t0:.0f}s", flush=True)
    if err > max(10, 0.02 * len(jobs)):
        raise SystemExit(f"{err} clips failed")


if __name__ == "__main__":
    main()
