#!/usr/bin/env bash
# Stock Pixal3D multi-view stage 1 on DexYCB s0 test contact frames: relative hand-object depth for V = 1, 2, 4 synced
# calibrated views (scripts/mv/mv_depth_test.py). Env: N (frames, default 80), VIEWS (default 1,2,4), SEEDS (default 0,1).
set -ex -o pipefail
W=/workspace; D=s3://xray-hands/train/b0_dexycb_s0_v1
mkdir -p $W/shards
aws s3 sync --quiet $D/shards $W/shards --exclude "*" --include "test_*"
aws s3 cp --quiet $D/index.parquet $W/index.parquet
aws s3 cp --quiet s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/gt.npz $W/gt.npz
aws s3 cp --quiet s3://xray-hands/raw/mano/MANO_UV_right.obj $W/MANO_UV_right.obj
pip install -q trimesh
python3 scripts/mv/mv_depth_test.py --shards $W/shards --index $W/index.parquet --lcd-gt $W/gt.npz --mano-obj $W/MANO_UV_right.obj \
  --n ${N:-80} --views ${VIEWS:-1,2,4} --seeds ${SEEDS:-0,1} --out $OUT/mv
