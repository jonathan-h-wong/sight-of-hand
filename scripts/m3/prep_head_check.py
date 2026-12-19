"""Deployed-box check data (CPU): the INSID3 box-test layout (scripts/insid3/prep_box_test.py) built from M3 samples, to
measure the frozen prompted amodal head (prompted_amodal_v2, DexYCB-trained) on HO3D, HOI4D, ARCTIC and E2 frames.

Per dataset: queries from any split (the head never trained on these datasets; E2: test) outside the reference
sequences, both hand and object visible, stratified by hand
occlusion (hand_hidden = 1 - hand modal px / hand amodal px, bins as DexYCB); references from the same dataset's train
split (ARCTIC train for E2), mostly visible, one per sequence. Classes are per dataset ("<ds>:hand", "<ds>:<object>")
so references never cross datasets. Masks: modal from the sample's label map; amodal ray-cast from the sample's own
hand / object mesh (no occluders) with the sample's K, so they match the samples the 3D model trains on.

    python scripts/m3/prep_head_check.py --data DATA --out DIR [--per-bin 75] [--n-ref 5]
writes DIR/{refs,queries}/<key>.jpg, <key>_{hand,obj}.png, <key>_{hand,obj}_amodal.png, <key>_joints.npy (21 x
(u, v, z): projected GT joints), refs.parquet, queries.parquet
(queries carry hand_cls / grasp_obj class names and dataset).
"""
import argparse
import io
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import m3_common as M  # noqa: E402
from sight_of_hand.amodal import raycast  # noqa: E402

OCC_BINS, OCC_LABELS = [0, 0.1, 0.3, 0.6, 1.01], ["0-10", "10-30", "30-60", ">60"]
SETS = {  # name: (S3 prefix, reference prefix)
    "ho3d": ("train/m3_ho3d_v1", "train/m3_ho3d_v1"),
    "hoi4d": ("train/m3_hoi4d_v1", "train/m3_hoi4d_v1"),
    "arctic": ("train/m3_arctic_v1", "train/m3_arctic_v1"),
    "e2": ("eval/m3_e2_arctic_s05_ego_v1", "train/m3_arctic_v1"),
}


def obj_class(ds, g):
    """HOI4D object ids are '<Category>/<instance>'; instances rarely recur across train/val sequences, so classes
    are categories there. Elsewhere the object itself (YCB model / ARCTIC object)."""
    return f"{'arctic' if ds == 'e2' else ds}:{g.split('/')[0] if ds == 'hoi4d' else g}"


def with_occ(idx):
    idx = idx.copy()
    idx["hand_hidden"] = 1 - idx.hand_modal_px / idx.hand_amodal_px.clip(lower=1)
    idx["obj_occluded_by_hand_frac"] = 1 - idx.obj_modal_px / idx.obj_amodal_px.clip(lower=1)  # approx: all occluders
    idx["occ_bin"] = pd.cut(idx.hand_hidden, OCC_BINS, labels=OCC_LABELS, right=False).astype(str)
    return idx[(idx.hand_modal_px > 0) & (idx.obj_modal_px > 0)]


def pick_queries(v, per_bin, rng):
    out = []
    for b in OCC_LABELS:
        g = v[v.occ_bin == b]
        cap = max(3, -(-per_bin // max(g.seq.nunique(), 1)))  # spread over sequences
        g = g.iloc[rng.permutation(len(g))].groupby("seq", group_keys=False).head(cap)
        out.append(g.head(per_bin))
    return pd.concat(out)


def pick_refs(tr, ds, n, rng):
    out = []

    def pick(c, area, cls):
        if not len(c):
            return
        lo, hi = c[area].quantile([0.4, 0.9])
        c = c[(c[area] >= lo) & (c[area] <= hi)]
        c = c.iloc[rng.permutation(len(c))].drop_duplicates("seq")
        out.append(c.head(n).assign(cls=cls))

    hc = tr[tr.hand_hidden < 0.1]
    pick(hc, "hand_modal_px", f"{'arctic' if ds == 'e2' else ds}:hand")
    oc = tr[tr.obj_occluded_by_hand_frac < 0.1].assign(oc=lambda d: [obj_class(ds, g) for g in d.grasp_obj])
    for cls, g in oc.groupby("oc"):
        pick(g, "obj_modal_px", cls)
    return pd.concat(out)


class Meshes:
    def __init__(self, data):
        import pickle

        class Stub:  # chumpy objects in the MANO pickle; only the plain face array is needed
            def __init__(self, *a, **k):
                pass

            def __setstate__(self, st):
                pass

        class U(pickle.Unpickler):
            def find_class(self, mod, name):
                return Stub if mod.startswith("chumpy") else super().find_class(mod, name)

        self.faces = {}
        for s in ("left", "right"):
            with open(Path(data) / "mano" / "mano_v1_2" / "models" / f"MANO_{s.upper()}.pkl", "rb") as f:
                self.faces[s] = np.asarray(U(f, encoding="latin1").load()["f"], np.int64)
        self.root, self.ycb = Path(data) / "dexycb" / "models", {}

    def obj(self, z):
        if "obj_v" in z:
            V0, F0 = z["obj_v"].astype(np.float64), z["obj_f"].astype(np.int64)
        else:
            import trimesh
            from sight_of_hand.amodal.dexycb import YCB
            y = int(z["ycb"])
            if y not in self.ycb:
                m = trimesh.load(self.root / YCB[y] / "textured_simple.obj", process=False, force="mesh")
                self.ycb[y] = (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64))
            V0, F0 = self.ycb[y]
        P = z["obj_pose"].astype(np.float64)
        return V0 @ P[:, :3].T + P[:, 3], F0


def write(sample, outdir, meshes):
    key, s = sample
    img = Image.open(io.BytesIO(s["jpg"]))
    lab = np.asarray(Image.open(io.BytesIO(s["png"])))
    z = np.load(io.BytesIO(s["npz"]), allow_pickle=False)
    H, W = lab.shape
    hv, hf = z["hand_v"].astype(np.float64), meshes.faces[str(z["side"])]
    ov, of = meshes.obj(z)
    K = z["K"].astype(np.float64)
    am = {"hand": raycast.render([(hv, hf)], K, H, W, {"t": 0})["t_amodal"],
          "obj": raycast.render([(ov, of)], K, H, W, {"t": 0})["t_amodal"]}
    J = z["joints"].astype(np.float64)  # 21 joints, mano_fit order: 16 regressed (0 = wrist) + 5 tips (thumb..pinky)
    uv = (J @ K.T)[:, :2] / J[:, 2:3]
    np.save(outdir / f"{key}_joints.npy", np.c_[uv, J[:, 2]].astype(np.float32))  # pixel u, v and depth (m)
    img.save(outdir / f"{key}.jpg", quality=95)
    for part, lv in (("hand", 1), ("obj", 2)):
        Image.fromarray((lab == lv).astype(np.uint8) * 255).save(outdir / f"{key}_{part}.png")
        Image.fromarray(am[part].astype(np.uint8) * 255).save(outdir / f"{key}_{part}_amodal.png")
    return key, bool(am["hand"].any() and am["obj"].any())


def fetch(s3, prefix, shard, keys, work):
    p = Path(work) / prefix.replace("/", "_") / shard
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        M.retry(lambda: s3.download_file(M.BUCKET, f"{prefix}/shards/{shard}", str(p)))
    out = {}
    with tarfile.open(p) as tf:
        for m in tf:
            k, ext = m.name.rsplit(".", 1)
            if k in keys:
                out.setdefault(k, {})[ext] = tf.extractfile(m).read()
    p.unlink()  # HOI4D shards are ~400 MB each
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="mano/ and dexycb/models")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/head_check_shards")
    ap.add_argument("--sets", default="ho3d,hoi4d,arctic,e2")
    ap.add_argument("--per-bin", type=int, default=75)
    ap.add_argument("--n-ref", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--heldout", action="store_true", help="queries from the val splits (E2: test) only, for a head "
                    "trained on the train splits")
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    meshes = Meshes(a.data)
    allq, allr = [], []
    for ds in a.sets.split(","):
        prefix, rprefix = SETS[ds]
        r = with_occ(M.s3_parquet(s3, f"{rprefix}/index.parquet"))
        r = pick_refs(r[r.split == "train"], ds, a.n_ref, rng)
        q = with_occ(M.s3_parquet(s3, f"{prefix}/index.parquet"))
        # the head has never seen these datasets, so any split is held out for it; only reference sequences are not
        if a.heldout:  # val splits (E2: test) only: sequences no head-training frame comes from
            q = q[q.split == ("test" if ds == "e2" else "val")]
        else:
            q = q[q.split == "test"] if ds == "e2" else q[~q.seq.isin(set(r.seq))]
        q = pick_queries(q, a.per_bin, rng)
        q = q.assign(dataset_set=ds, hand_cls=f"{'arctic' if ds == 'e2' else ds}:hand",
                     grasp_obj=[obj_class(ds, g) for g in q.grasp_obj])
        q = q[q.grasp_obj.isin(set(r.cls))]  # an object class needs train references
        if ds == "e2":
            r = r.iloc[0:0]  # E2 reuses the ARCTIC references
        print(f"{ds}: {len(q)} queries {q.occ_bin.value_counts().to_dict()}, {len(r)} refs ({r.cls.nunique()} classes)",
              flush=True)
        for kind, df, pre in (("queries", q, prefix), ("refs", r, rprefix)):
            d = out / kind
            d.mkdir(parents=True, exist_ok=True)
            todo = df[np.array([not (d / f"{k}_joints.npy").exists() for k in df.key], bool)]
            with ThreadPoolExecutor(a.workers) as ex:
                got = {}
                for part in ex.map(lambda sh: fetch(s3, pre, sh[0], set(sh[1].key), a.work), todo.groupby("shard")):
                    got.update(part)
                bad = [k for k, ok in ex.map(lambda kv: write(kv, d, meshes), got.items()) if not ok]
            if bad:
                print(f"  {kind}: {len(bad)} empty amodal renders dropped", flush=True)
                df = df[~df.key.isin(bad)]
            (allq if kind == "queries" else allr).append(df)
    qs = pd.concat(allq).reset_index(drop=True)
    refs = pd.concat(allr).reset_index(drop=True)
    refs["shot"] = refs.groupby("cls").cumcount()
    keep = ["key", "dataset_set", "seq", "side", "W", "H", "grasp_obj", "hand_cls", "occ_bin", "hand_hidden",
            "obj_occluded_by_hand_frac", "hand_modal_px", "obj_modal_px", "hand_amodal_px", "obj_amodal_px"]
    qs[keep].to_parquet(out / "queries.parquet")
    refs[["key", "cls", "shot", "seq", "side", "hand_modal_px", "obj_modal_px"]].to_parquet(out / "refs.parquet")
    print(f"done: {len(qs)} queries, {len(refs)} refs, {refs.cls.nunique()} classes", flush=True)


if __name__ == "__main__":
    main()
