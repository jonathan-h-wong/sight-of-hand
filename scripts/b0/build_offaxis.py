"""Build the C1 "unwarped" (off-axis) layout from existing encodings, no GPU and no re-encode:

  <out>/<split>/shape_latents, ss_latents   -> symlinks to the C1 crop encoding (same cube, same latents)
  <out>/<split>/renders_cond/<key>/view00.png -> symlink to B0's padded full frame (the original, unwarped image)
  <out>/<split>/renders_cond/<key>/transforms.json  camera_angle_x of the padded frame; one frame marked "offaxis"
        with transform_matrix = sight_of_hand.b0.offaxis.c2w(R) (R from the crop record in view00_scale.json)
  <out>/<split>/renders_cond/metadata.csv  B0's, restricted to the crop's keys

    python build_offaxis.py --crop /workspace/ch/train --b0 /workspace/b0/train --out /workspace/ua/train
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sight_of_hand.b0 import crop as C  # noqa: E402
from sight_of_hand.b0 import offaxis as O  # noqa: E402

LAT = "shape_latents/shape_enc_next_dc_f16c32_fp16_512_view"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True, help="C1 crop split dir (shape_latents/, ss_latents/)")
    ap.add_argument("--b0", required=True, help="B0 split dir (renders_cond/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    crop, b0, out = Path(a.crop), Path(a.b0), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("shape_latents", "ss_latents"):
        if not (out / sub).exists():
            os.symlink(crop / sub, out / sub)
    keys = sorted(p.name for p in (crop / LAT).iterdir() if p.is_dir())
    rc = out / "renders_cond"
    rc.mkdir(exist_ok=True)

    def one(key):
        src = b0 / "renders_cond" / key
        if not (src / "view00.png").exists():
            return None
        geo = C.from_record(json.loads((crop / LAT / key / "view00_scale.json").read_text()))
        cax = float(json.loads((src / "transforms.json").read_text())["camera_angle_x"])
        d = rc / key
        d.mkdir(exist_ok=True)
        if not (d / "view00.png").exists():
            os.symlink(src / "view00.png", d / "view00.png")
        (d / "transforms.json").write_text(json.dumps({
            "camera_angle_x": cax, "mesh_scale": geo["mesh_scale"],
            "frames": [{"file_path": "view00.png", "camera_angle_x": cax, "offaxis": True,
                        "transform_matrix": O.c2w(geo["R"]).tolist()}]}))
        return key

    with ThreadPoolExecutor(32) as ex:
        done = [k for k in ex.map(one, keys) if k]
    md = pd.read_csv(b0 / "renders_cond" / "metadata.csv")
    md[md.sha256.isin(set(done))].to_csv(rc / "metadata.csv", index=False)
    print(f"{len(done)} / {len(keys)} keys -> {out}", flush=True)


if __name__ == "__main__":
    main()
