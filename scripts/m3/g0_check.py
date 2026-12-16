"""G0 check of M3 builder shards: overlays (photo | label tint | projected hand + object vertices) for N samples, and for
HO3D the modal IoU of our ray-cast label maps against the released rendered segmentations (half resolution; blue
(0,0,255) = hand, green (0,255,0) = object, as decoded from HO3D_v3_segmentations_rendered).

    python scripts/m3/g0_check.py --shards DIR/*.tar --out DIR --n 50 [--ho3d-seg UNZIPPED_SEG_ROOT] [--data DATA]
"""
import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import m3_common as M  # noqa: E402


def samples(paths):
    for p in paths:
        cur, key = {}, None
        with tarfile.open(p) as tf:
            for m in tf:
                k, ext = m.name.rsplit(".", 1)
                if k != key and cur:
                    yield key, cur
                    cur = {}
                key = k
                cur[ext] = tf.extractfile(m).read()
        if cur:
            yield key, cur


def obj_cam(z, data):
    P = z["obj_pose"].astype(np.float64)
    if "obj_v" in z:
        V0 = z["obj_v"].astype(np.float64)
    else:
        import trimesh
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from sight_of_hand.amodal.dexycb import YCB
        V0 = np.asarray(trimesh.load(Path(data) / "dexycb" / "models" / YCB[int(z["ycb"])] / "textured_simple.obj",
                                     process=False, force="mesh").vertices)
    return V0 @ P[:, :3].T + P[:, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ho3d-seg")
    ap.add_argument("--data")
    ap.add_argument("--hoi4d-cd", help="build_hoi4d.py --cd-cache dir: score HOI4D samples vs released 2D masks")
    a = ap.parse_args()
    from PIL import Image
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ious, hoi, k, zp = [], [], 0, None
    for key, f in samples(a.shards):
        z = np.load(io.BytesIO(f["npz"]))
        if k < a.n:
            M.overlay(f["jpg"], f["png"], f["npz"], None, out / f"{key}.jpg", obj_cam(z, a.data) if a.data else None)
            k += 1
        if a.ho3d_seg and key.startswith("ho3d__"):
            _, sp, seq, fr = key.split("__")
            p = Path(a.ho3d_seg) / sp / seq / "seg" / f"{int(fr):04d}.png"
            if not p.exists():
                continue
            seg = np.asarray(Image.open(p).convert("RGB"))
            lab = np.asarray(Image.open(io.BytesIO(f["png"])).resize(seg.shape[1::-1], Image.NEAREST))
            r = {"key": key}
            for name, li, col in (("hand", 1, (0, 0, 255)), ("obj", 2, (0, 255, 0))):
                g = np.all(seg == col, -1)
                m = lab == li
                r[name] = float((g & m).sum() / max(1, (g | m).sum()))
            ious.append(r)
        if a.hoi4d_cd and key.startswith("hoi4d__"):
            if zp is None:
                import build_hoi4d as BH
                zp = BH.Zips(a.hoi4d_cd)
            _, q, fr, _s = key.split("__")
            parts = q.split("_", 1)
            q = parts[0] + "/" + parts[1].replace("_", "/")
            raw = zp.read("ann", f"HOI4D_annotations/{q}/2Dseg/mask/{int(fr):05d}.png")
            if raw is None:
                continue
            seg = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            lab = np.asarray(Image.open(io.BytesIO(f["png"])).resize(seg.shape[1::-1], Image.NEAREST))
            r = {"key": key}
            for cname, col in (("c_0_128_0", (0, 128, 0)), ("c_128_0_0", (128, 0, 0))):
                g = np.all(seg == col, -1)
                for name, li in (("hand", 1), ("obj", 2)):
                    m = lab == li
                    r[f"{name}_vs_{cname}"] = float((g & m).sum() / max(1, (g | m).sum()))
                    r[f"{name}_prec_{cname}"] = float((g & m).sum() / max(1, m.sum()))  # HOI4D hand masks hold the forearm
            hoi.append(r)
    if ious:
        import pandas as pd
        d = pd.DataFrame(ious)
        d.to_csv(out / "ho3d_iou.csv", index=False)
        s = {"n": len(d), "hand_iou_median": float(d.hand.median()), "obj_iou_median": float(d.obj.median()),
             "hand_iou_mean": float(d.hand.mean()), "obj_iou_mean": float(d.obj.mean())}
        (out / "ho3d_iou.json").write_text(json.dumps(s, indent=1))
        print(s)
    if hoi:
        import pandas as pd
        d = pd.DataFrame(hoi)
        d.to_csv(out / "hoi4d_iou.csv", index=False)
        s = {"n": len(d), **{c: float(d[c].median()) for c in d.columns if c != "key"}}
        (out / "hoi4d_iou.json").write_text(json.dumps(s, indent=1))
        print(s)
    print("overlays:", k)


if __name__ == "__main__":
    main()
