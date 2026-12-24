#!/usr/bin/env bash
# RealSense depth: relative hand-object depth on the multi-view test's 80 frames (scripts/mv/sensor_depth_test.py). CPU.
set -ex -o pipefail
W=/workspace; OUT=${OUT:-/workspace/out}; D=s3://xray-hands/train/b0_dexycb_s0_v1
mkdir -p $W/shards
pip install -q scipy trimesh pillow
aws s3 sync --quiet $D/shards $W/shards --exclude "*" --include "test_*"
aws s3 cp --quiet $D/index.parquet $W/index.parquet
aws s3 cp --quiet s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/gt.npz $W/gt.npz
aws s3 cp --quiet s3://xray-hands/raw/mano/MANO_UV_right.obj $W/MANO_UV_right.obj
python3 scripts/mv/sensor_depth_test.py --shards $W/shards --index $W/index.parquet --lcd-gt $W/gt.npz \
  --mano-obj $W/MANO_UV_right.obj --raw s3://xray-hands/raw/dexycb --n ${N:-80} --out $OUT/sensor
