#!/usr/bin/env bash
# Novel views of camera A's crop + reprojection / silhouette checks (scripts/mv/nvs_views.py) on a light GPU pod
# (scripts/runpod/light_gpu_bootstrap.sh; BOOT=scripts/runpod/light_gpu_bootstrap.sh). Env: BACKEND (seva), N (80),
# CALIB (6 extra frames to pick SEVA's camera_scale), SCALES (1,2,3), VARIANTS (fused,hand,obj), CFG (3), STEPS (50).
set -ex -o pipefail
W=/workspace; D=s3://xray-hands/train/b0_dexycb_s0_v1
mkdir -p $W/shards
aws s3 sync --quiet $D/shards $W/shards --exclude "*" --include "test_*" &
aws s3 cp --quiet $D/index.parquet $W/index.parquet
aws s3 cp --quiet s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/gt.npz $W/gt.npz
aws s3 cp --quiet s3://xray-hands/raw/mano/MANO_UV_right.obj $W/MANO_UV_right.obj
apt-get update -qq && apt-get install -y -qq git python3-pip python3-dev libgl1 libglib2.0-0 > /dev/null
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
if [ "${BACKEND:-seva}" = seva ]; then
  git clone -q https://github.com/Stability-AI/stable-virtual-camera $W/seva
  git -C $W/seva checkout -q fe19948e9b7bea261ab2db780a59656131404a83  # pinned
  pip install -q -e $W/seva
fi
pip install -q transformers==4.57.3 trimesh scipy pandas pyarrow opencv-python-headless "numpy<2"
python3 -c "import transformers, numpy, torch; print(transformers.__version__, numpy.__version__, torch.__version__, torch.cuda.is_available())"
wait
python3 scripts/mv/nvs_views.py --backend ${BACKEND:-seva} --shards $W/shards --index $W/index.parquet --lcd-gt $W/gt.npz \
  --mano-obj $W/MANO_UV_right.obj --n ${N:-80} --calib ${CALIB:-6} --scales ${SCALES:-1,2,3} \
  --variants ${VARIANTS:-fused,hand,obj} --cfg ${CFG:-3} --steps ${STEPS:-50} --out $OUT/nvs
