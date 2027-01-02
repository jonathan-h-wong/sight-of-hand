"""2D box tables for the M2 box-crop encodes (encode_b0.py --crop-boxes) and train_pair.py's meta (--meta), from the
M2 ForeHOI index (scripts/m2/forehoi_build.py) and the M2 head's measured box errors (train_prompted.py --synth-val
-> jitter.json). Every box, train and val, is the GT vertex box with one (dx, dy, log scale) error resampled from
the M2 head's held-out synthetic errors (sight_of_hand.joint.boxcrop.jitter_box_empirical), as M1's train boxes
were with head v2's errors. Frames are 512 x 512.

Writes <out>/boxes_{hand,obj}_{train,val}.parquet (key, box, box_src) and meta_{train,val}.parquet (key, box_hand,
box_obj, gt_box_hand, gt_box_obj, box_src_hand, box_src_obj).

    python make_boxes_m2.py --index index.parquet --jitter jitter.json --out boxes/
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.joint import boxcrop as BC  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--jitter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512, help="square frames (ForeHOI)")
    ap.add_argument("--wh", default="", help="W,H of the frames if not square (scene renders: 640,480)")
    a = ap.parse_args()
    idx = pd.read_parquet(a.index)
    err = json.load(open(a.jitter))
    FW, FH = map(int, a.wh.split(",")) if a.wh else (a.size, a.size)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, g in idx.groupby("split"):
        g = g[g.gt_box_hand.notna() & g.gt_box_obj.notna()]
        meta = {"key": list(g.key)}
        for part in ("hand", "obj"):
            bs = []
            for k, b in zip(g.key, g[f"gt_box_{part}"]):
                rng = np.random.default_rng([zlib.crc32(f"{k}/{part}".encode()), 7])
                bs.append([float(x) for x in BC.jitter_box_empirical(b, rng, err[part], W=FW, H=FH)])
            pd.DataFrame({"key": g.key.values, "box": bs, "box_src": "jitter_m2"}).to_parquet(
                out / f"boxes_{part}_{split}.parquet")
            meta[f"box_{part}"] = bs
            meta[f"gt_box_{part}"] = [list(map(float, b)) for b in g[f"gt_box_{part}"]]
            meta[f"box_src_{part}"] = ["jitter_m2"] * len(g)
        pd.DataFrame(meta).to_parquet(out / f"meta_{split}.parquet")
        print(split, len(g), "boxes", flush=True)
    sd = {p: {k: err[p][k] for k in ("sd_centre", "sd_logscale", "mean_logscale", "n")} for p in ("hand", "obj")}
    (out / "jitter_used.json").write_text(json.dumps(sd, indent=1))
    print(sd)


if __name__ == "__main__":
    main()
