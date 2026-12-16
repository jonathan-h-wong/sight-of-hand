# Molmo3-8B zero-shot on the M3 deployed-box check frames (light GPU pod, scripts/runpod/light_gpu_bootstrap.sh):
# scripts/m3/molmo_check.py (side-specific hand, held-object, amodal and point prompts; batch-1 latency), then the frozen
# prompted head (v2) with Molmo3 prompts in place of INSID3's. Scoring runs offline (scripts/m3/analyze_molmo_check.py).
set -ex -o pipefail
W=/workspace
# transformers >= 5.26 (Molmo3 support) needs Python >= 3.11; the CUDA image's Python is 3.10
pip install -q uv && uv venv -q -p 3.11 $W/venv && . $W/venv/bin/activate
uv pip install -q "torch==2.11.*" "torchvision==0.26.*" --index-url https://download.pytorch.org/whl/cu126
uv pip install -q "transformers==5.26.*" accelerate "huggingface_hub[hf_xet]" pandas pyarrow scipy pillow tabulate \
  opencv-python-headless boto3
mkdir -p $W/data && aws s3 cp --quiet ${DATA:-s3://xray-hands/work/m3/head_check/data.tar} - | tar -xf - -C $W/data
R8=db451fdf86e5802c4ec6f391409c698752b1391f  # pinned, as in scripts/molmo3/jobs/molmo3_box_test.sh
for i in 1 2 3; do hf download allenai/Molmo3-8B --revision $R8 --local-dir $W/Molmo3-8B && break; sleep 30; done
python3 scripts/m3/molmo_check.py --data $W/data --model $W/Molmo3-8B --out $OUT/molmo --latency ${LATENCY:-40}
# frozen head with Molmo3 prompts: hand = "<side> hand", object = "object the <side> hand is holding" (name if empty)
python3 - <<'EOF'
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
m, o = Path("/workspace/out/molmo/masks"), Path("/workspace/molmo_prompts"); o.mkdir(exist_ok=True)
for k in pd.read_parquet("/workspace/data/queries.parquet").key:
    Image.open(m / f"{k}_hand_side.png").save(o / f"{k}_hand_k5.png")
    a = np.asarray(Image.open(m / f"{k}_obj_held_side.png")) > 127
    if not a.any():
        a = np.asarray(Image.open(m / f"{k}_obj_name.png")) > 127
    Image.fromarray(a.astype(np.uint8) * 255).save(o / f"{k}_obj_k5.png")
EOF
aws s3 cp --quiet ${CKPT:-s3://xray-hands/work/b0/jobs/prompted_amodal_v2/out/run/ckpt.pt} $W/ckpt.pt
python3 scripts/insid3/train_prompted.py --val-data $W/data --insid3-masks $W/molmo_prompts --shots 5 --out $OUT/v2_molmo \
  --eval-only $W/ckpt.pt || echo "head on Molmo3 prompts failed (non-fatal)"
