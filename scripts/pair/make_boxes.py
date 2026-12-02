"""2D box tables for box-driven crop encodes (encode_b0.py --crop-boxes): prep meta (prep_joint.py) -> per split
boxes_<part>_<split>.parquet (key, box). Train boxes are prep's (GT vertex box + empirical v2 box error); val boxes
are the deployed v2 boxes for the eval keys and jittered GT boxes for the rest, as prep wrote them.

    python make_boxes.py --meta meta_train.parquet meta_val.parquet --part hand --out boxes/
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", nargs="+", required=True, help="meta_<split>.parquet files (split from the name)")
    ap.add_argument("--part", choices=["hand", "obj"], default="hand")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in a.meta:
        split = Path(p).stem.split("_")[-1]
        m = pd.read_parquet(p)
        df = pd.DataFrame({"key": m.key, "box": [list(map(float, b)) for b in m[f"box_{a.part}"]],
                           "box_src": m[f"box_src_{a.part}"]})
        df.to_parquet(out / f"boxes_{a.part}_{split}.parquet")
        print(split, len(df), df.box_src.value_counts().to_dict())


if __name__ == "__main__":
    main()
