"""INSID3 prompt quality on synthetic prompted-head frames, with a real DexYCB comparison.

Reads one prepared part (insid3_m2.sh output: <key>.jpg, <key>.png = amodal hand, amodal obj, visible hand, visible
obj; <key>_ins.png = INSID3 hand / object masks). Per part it reports pixel IoU against the GT visible mask, the
share of prompt pixels outside the GT amodal mask, and the prompt's box IoU (largest components, as the head sees
it) against the GT amodal box. With --scene-index it splits by augmentation (aug_dup: a second copy of the object
in the scene, which INSID3 rightly marks too). With --real it prints the same box IoU for real DexYCB prompts.

    python synth_prompt_quality.py --frames pa/train --scene-index m2_scene_ig1/index.parquet --real eval_rows.parquet
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "insid3")]
from amodal_from_insid3 import big_components  # noqa: E402
from box_test import box_of  # noqa: E402

FR = None


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    i = np.prod(np.clip(hi - lo, 0, None))
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])  # noqa: E731
    return i / (area(a) + area(b) - i)


def one(k):
    ins = np.asarray(Image.open(FR / f"{k}_ins.png"))[..., :2] > 127
    g = np.asarray(Image.open(FR / f"{k}.png")) > 127
    out = {"key": k}
    for c, p in enumerate(("hand", "obj")):
        m, vis, amo = ins[..., c], g[..., 2 + c], g[..., c]
        out[f"{p}_px"] = int(m.sum())
        out[f"{p}_vis_iou"] = (m & vis).sum() / max((m | vis).sum(), 1)
        out[f"{p}_spill"] = (m & ~amo).sum() / max(m.sum(), 1)
        out[f"{p}_box_iou"] = box_iou(box_of(big_components(m)) if m.any() else None, box_of(amo))
    return out


def init(fr):
    global FR
    FR = Path(fr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="prepared part dir (index*.parquet + frames + _ins.png)")
    ap.add_argument("--scene-index", help="the scene set's index.parquet (aug_* columns)")
    ap.add_argument("--real", help="train_prompted.py eval_rows parquet (DexYCB; ins_iou = prompt box IoU)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", help="per-frame table (parquet)")
    a = ap.parse_args()
    fr = Path(a.frames)
    idx = pd.concat([pd.read_parquet(f) for f in sorted(fr.glob("index*.parquet"))]).drop_duplicates("key")
    idx = idx[[(fr / f"{k}_ins.png").exists() for k in idx.key]]
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(fr,)) as ex:
        d = pd.DataFrame(list(ex.map(one, idx.key, chunksize=64)))
    for p in ("hand", "obj"):
        b = d[f"{p}_box_iou"]
        print(f"synthetic {p}: n {len(d)}, empty {(d[f'{p}_px'] == 0).mean():.3f}, pixel IoU vs GT visible (median) "
              f"{d[f'{p}_vis_iou'].median():.2f}, spill outside GT amodal {d[f'{p}_spill'].mean():.3f}, "
              f"prompt box IoU mean {b.mean():.2f}, < 0.3 {(b < 0.3).mean():.3f}")
    if a.scene_index:
        s = pd.read_parquet(a.scene_index)
        d = d.merge(s[["key"] + [c for c in s.columns if c.startswith("aug_")]], on="key", how="left")
        for c in [c for c in d.columns if c.startswith("aug_") and d[c].nunique() > 1]:
            print(d.groupby(c).agg(n=("key", "size"), obj_box_iou=("obj_box_iou", "mean"),
                                   obj_bad=("obj_box_iou", lambda x: (x < 0.3).mean()),
                                   hand_box_iou=("hand_box_iou", "mean")).round(3))
    if a.real:
        r = pd.read_parquet(a.real).query("prompt == 'insid3'")
        for p in ("hand", "obj"):
            x = r[r.part == p].ins_iou
            print(f"real DexYCB {p}: n {len(x)}, prompt box IoU mean {x.mean():.2f}, < 0.3 {(x < 0.3).mean():.3f}")
    if a.out:
        d.to_parquet(a.out)


if __name__ == "__main__":
    main()
