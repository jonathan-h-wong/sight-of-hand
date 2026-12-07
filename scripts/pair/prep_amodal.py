"""Per-token amodal channels for the paired exchange gate (sight_of_hand.pair.amodal), CPU.

For every key with both crop records: read that frame's four masks (hand/object amodal/modal) from a mask store, build
the three channel maps and sample them at each part's 16^3 token centres -> <out>/<key>.npz with hand, obj:
(4096, 3) uint8 (fraction * 255).

Mask sources: --source gt reads s3://xray-hands/masks/amodal_v1 (rendered GT); --corrupt N randomly dilates or erodes
each mask by up to N px (a stand-in for predicted-mask error until predicted masks exist for the training frames).

    python prep_amodal.py --hand-geo 'hand_geo_*.parquet' --obj-geo obj_geo_train.parquet --amodal-index index.parquet \\
        --out /workspace/amodal_train --corrupt 3 --workers 16
"""
import argparse
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.pair import amodal as A  # noqa: E402

_W = {}


def key_parts(key):
    """'20200709-subject-01__20200709_142123__836212060125__000020' -> (seq, cam, frame)."""
    subj, seq, cam, fr = key.split("__")
    return f"{subj}/{seq}", str(cam), int(fr)


def work(job):
    from sight_of_hand.amodal import store
    from sight_of_hand.amodal.raycast import unpack
    (seq, cam), items = job
    out = Path(_W["out"])
    try:
        z = store.read_npz("dexycb", items[0][1])
    except Exception as e:
        return 0, f"{seq}/{cam}: {e}"
    W = json.loads(str(z["meta"]))["W"]
    Ks = z["K"]
    n = 0
    for key, row in items:
        i = int(row["row"])
        masks = {k: unpack(z[k][i], W) for k in store.NAMES}
        if _W["corrupt"]:
            masks = A.corrupt(masks, np.random.default_rng(abs(hash(key)) % (2 ** 32)), _W["corrupt"])
        K = Ks[i] if Ks.ndim == 3 else Ks
        maps = A.channel_maps(masks, _W["box"])
        ch = {p: (A.token_channels(maps, K, _W["geo"][p][key]) * 255).round().astype(np.uint8) for p in ("hand", "obj")}
        np.savez_compressed(out / f"{key}.npz", **ch)
        n += 1
    return n, None


def init(geo, out, corrupt, box):
    _W.update(geo=geo, out=out, corrupt=corrupt, box=box)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-geo", nargs="+", required=True)
    ap.add_argument("--obj-geo", nargs="+", required=True)
    ap.add_argument("--amodal-index", required=True)
    ap.add_argument("--source", choices=["gt"], default="gt")
    ap.add_argument("--corrupt", type=int, default=0)
    ap.add_argument("--box", type=int, default=9)
    ap.add_argument("--keys", help="optional key list (text file)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    geo = {}
    for p, pats in (("hand", a.hand_geo), ("obj", a.obj_geo)):
        df = pd.concat([pd.read_parquet(f) for pat in pats for f in sorted(glob.glob(pat))]).drop_duplicates("key")
        geo[p] = {r["key"]: C.from_record(r) for r in df.to_dict("records")}
    keys = sorted(set(geo["hand"]) & set(geo["obj"]))
    if a.keys:
        want = set(Path(a.keys).read_text().split())
        keys = [k for k in keys if k in want]
    idx = pd.read_parquet(a.amodal_index)
    idx = idx[idx.dataset == "dexycb"].set_index(["seq", "cam", "frame"])
    groups = {}
    miss = 0
    for k in keys:
        s, c, f = key_parts(k)  # the index stores cam as a string
        if (s, c, f) not in idx.index:
            miss += 1
            continue
        groups.setdefault((s, c), []).append((k, idx.loc[(s, c, f)].to_dict()))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    print(f"{len(keys)} keys, {miss} without masks, {len(groups)} (seq, cam) groups", flush=True)
    done, errs = 0, []
    with Pool(a.workers, initializer=init, initargs=(geo, a.out, a.corrupt, a.box)) as pool:
        for i, (n, e) in enumerate(pool.imap_unordered(work, list(groups.items()), chunksize=4)):
            done += n
            if e:
                errs.append(e)
            if i % 200 == 0:
                print(f"{i}/{len(groups)} groups, {done} keys", flush=True)
    json.dump({"keys": done, "missing_masks": miss, "errors": errs[:20], "n_errors": len(errs),
               "corrupt": a.corrupt, "box": a.box}, open(Path(a.out) / "summary.json", "w"), indent=1)
    print(f"done: {done} keys, {len(errs)} group errors", flush=True)


if __name__ == "__main__":
    main()
