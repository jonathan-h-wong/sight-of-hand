"""DexYCB RealSense D415 aligned depth (active IR stereo, uint16 mm) -> the per-pixel npz format of moge_masked.py."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
frames, raw, out = sys.argv[1:4]
f = pd.read_parquet(sys.argv[4]); Path(out).mkdir(parents=True, exist_ok=True); n = 0
for r in f.itertuples():
    p = Path(raw) / r.seq / r.serial / f"aligned_depth_to_color_{r.frame:06d}.png"
    if not p.exists(): continue
    d = np.asarray(Image.open(p)).astype(np.float32) / 1000.0
    lab = np.asarray(Image.open(Path(frames) / f"{r.key}.png"))
    vv, uu = np.nonzero(lab > 0)
    np.savez(Path(out) / f"{r.key}.npz", uv=np.stack([uu, vv], 1).astype(np.int16), lab=lab[vv, uu].astype(np.uint8),
             depth=d[vv, uu], valid=d[vv, uu] > 0); n += 1
print(n, "frames")
