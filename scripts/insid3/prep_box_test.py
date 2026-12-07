"""INSID3 box test, data prep (CPU, run locally): references and queries from DexYCB s0, with GT masks.

Classes: 'hand' and each grasped YCB object category (20). INSID3 is one-shot in-context segmentation: per class we
pick reference frames (image + GT modal mask) from the TRAIN split, and query frames from the VAL split (disjoint
sequences). The test asks whether the bounding box of INSID3's predicted mask matches the bounding box of the GT
modal (visible) mask, so references and GT both use modal masks.

  references  per class, N_REF candidates from distinct train sequences (and cameras), mostly visible
              (hand_visible_frac > 0.9 / obj_occluded_by_hand_frac < 0.1), modal area between the class's 40th and
              90th percentile; hand references mix right and left hands
  queries     val frames with both hand and object visible, up to --per-obj per grasped object, spread over
              sequences and cameras; occlusion bin from the amodal index as in eval_b0
  writes      <out>/{refs,queries}/<key>.jpg (full 640x480 frame), <key>_{hand,obj}.png (modal masks, 0/255) and
              <key>_{hand,obj}_amodal.png; <out>/refs.parquet, <out>/queries.parquet; then tar <out> to S3

    python scripts/insid3/prep_box_test.py --out /tmp/insid3_data --per-obj 30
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.amodal import store  # noqa: E402
from sight_of_hand.amodal.raycast import unpack  # noqa: E402

BUCKET = "xray-hands"
PREFIX = "train/b0_dexycb_s0_v1"
OCC_BINS, OCC_LABELS = [0, 0.1, 0.3, 0.6, 1.01], ["0-10", "10-30", "30-60", ">60"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-obj", type=int, default=30)
    ap.add_argument("--per-bin", type=int, default=80, help="minimum queries per hand-occlusion bin above 0-10%%")
    ap.add_argument("--n-ref", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query-split", default="val", help="split the --keys queries come from (test: the DexYCB "
                    "common benchmark split)")
    ap.add_argument("--keys", help="text file of val keys: these are the queries (references unchanged), e.g. the C1 "
                    "eval frames for the joint flow's deployed boxes")
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    rng = np.random.default_rng(a.seed)
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/index.parquet")["Body"].read()))
    sidx = store.read_index("dexycb").assign(serial=lambda d: d.cam.astype(str))
    cols = ["seq", "serial", "frame", "row", "shard", "offset", "size", "W", "hand_visible_frac",
            "obj_occluded_by_hand_frac", "obj_visible_frac"]
    v = idx.merge(sidx[cols].rename(columns={"shard": "mshard"}), on=["seq", "serial", "frame"], how="inner")
    v["hand_hidden"] = 1 - v.hand_visible_frac.fillna(0)
    v["occ_bin"] = pd.cut(v.hand_hidden, OCC_BINS, labels=OCC_LABELS, right=False).astype(str)
    both = v[(v.hand_modal_px > 0) & (v.obj_modal_px > 0)]

    # references (train)
    tr = both[both.split == "train"]
    refs = []

    def pick(cand, area, cls, n):
        lo, hi = cand[area].quantile([0.4, 0.9])
        c = cand[(cand[area] >= lo) & (cand[area] <= hi)]
        c = c.iloc[rng.permutation(len(c))].drop_duplicates("seq").drop_duplicates("serial")
        return c.head(n).assign(cls=cls)

    hc = tr[tr.hand_visible_frac > 0.9]
    refs.append(pd.concat([pick(hc[hc.side == "right"], "hand_modal_px", "hand", 3),
                           pick(hc[hc.side == "left"], "hand_modal_px", "hand", a.n_ref - 3)]))
    for o, g in tr[(tr.obj_occluded_by_hand_frac < 0.1)].groupby("grasp_obj"):
        refs.append(pick(g, "obj_modal_px", o, a.n_ref))
    refs = pd.concat(refs).reset_index(drop=True)
    refs["shot"] = refs.groupby("cls").cumcount()
    # queries (val)
    if a.keys:  # fixed query set; frames lacking a visible hand or object still get queries (INSID3 may return empty)
        want = set(open(a.keys).read().split())
        qs = v[(v.split == a.query_split) & v.key.isin(want)].drop_duplicates("key").reset_index(drop=True)
        print(f"--keys: {len(qs)} of {len(want)} keys found", flush=True)
    else:
        qs = []
    va = both[both.split == "val"]
    for o, g in ([] if a.keys else va.groupby("grasp_obj")):
        g = g.iloc[rng.permutation(len(g))]
        g = g.groupby(["seq", "serial"], group_keys=False).head(2)  # spread over sequences and cameras
        qs.append(g.head(a.per_obj))
    if not a.keys:
        qs = pd.concat(qs)
    rest = va[~va.key.isin(qs.key)]
    for b in ([] if a.keys else OCC_LABELS[1:]):  # hand-occlusion strata are thin in a random draw: top each up to --per-bin
        g = rest[rest.occ_bin == b]
        g = g.iloc[rng.permutation(len(g))].groupby(["seq", "serial"], group_keys=False).head(2)
        qs = pd.concat([qs, g.head(max(0, a.per_bin - int((qs.occ_bin == b).sum())))])
    qs = qs.reset_index(drop=True)
    print(f"refs {len(refs)} ({refs.cls.nunique()} classes), queries {len(qs)}; "
          f"query occ bins {qs.occ_bin.value_counts().to_dict()}; sides {qs.side.value_counts().to_dict()}", flush=True)

    out = Path(a.out)
    npz_cache = {}

    def gt(r):
        ck = (r.seq, r.serial)
        if ck not in npz_cache:
            npz_cache[ck] = store.read_npz("dexycb", {"shard": r["mshard"], "offset": r["offset"], "size": r["size"]})  # r.size is Series.size
        z = npz_cache[ck]
        return {n: unpack(z[n][int(r["row"])], int(r["W"])) for n in store.NAMES}

    def write(sub, df):
        d = out / sub
        d.mkdir(parents=True, exist_ok=True)
        for sh, g in df.groupby("shard"):
            body = io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/shards/{sh}")["Body"].read())
            want = set(g.key)
            with tarfile.open(fileobj=body) as tf:
                for m in tf:
                    k, ext = m.name.rsplit(".", 1)
                    if k in want and ext == "jpg":
                        (d / f"{k}.jpg").write_bytes(tf.extractfile(m).read())

            def masks(r):
                m = gt(r)
                for p in ("hand", "obj"):
                    Image.fromarray((m[f"{p}_modal"] * 255).astype(np.uint8)).save(d / f"{r.key}_{p}.png")
                    Image.fromarray((m[f"{p}_amodal"] * 255).astype(np.uint8)).save(d / f"{r.key}_{p}_amodal.png")

            with ThreadPoolExecutor(16) as ex:
                list(ex.map(masks, [r for _, r in g.iterrows()]))
            npz_cache.clear()
            print(f"{sub}: shard {sh} ({len(g)})", flush=True)

    write("refs", refs.drop_duplicates("key"))
    write("queries", qs)
    keep = ["key", "seq", "serial", "frame", "split", "kind", "grasp_obj", "side", "hand_modal_px", "obj_modal_px",
            "hand_visible_frac", "obj_occluded_by_hand_frac", "obj_visible_frac", "hand_hidden", "occ_bin"]
    refs[keep + ["cls", "shot"]].to_parquet(out / "refs.parquet")
    qs[keep].to_parquet(out / "queries.parquet")
    missing = [k for k in qs.key if not (out / "queries" / f"{k}.jpg").exists()]
    print(f"done; missing query images: {len(missing)}", flush=True)


if __name__ == "__main__":
    main()
