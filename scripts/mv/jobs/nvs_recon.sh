#!/usr/bin/env bash
# Stock Pixal3D multi-view stage 1 from camera A + generated views (scripts/mv/nvs_recon.py) vs monocular and real
# cameras, fused and separate hand / object. Pixal3D GPU pod (b0_gpu_bootstrap.sh). Env: GEN_JOB (the nvs_views job),
# N (80), SEEDS (0), CONDS (comma list; default all).
set -ex -o pipefail
W=/workspace; D=s3://xray-hands/train/b0_dexycb_s0_v1
mkdir -p $W/shards $W/gen
aws s3 sync --quiet $D/shards $W/shards --exclude "*" --include "test_*"
aws s3 cp --quiet $D/index.parquet $W/index.parquet
aws s3 cp --quiet s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/gt.npz $W/gt.npz
aws s3 cp --quiet s3://xray-hands/raw/mano/MANO_UV_right.obj $W/MANO_UV_right.obj
[ -n "${GEN_JOB:-}" ] && aws s3 sync --quiet s3://xray-hands/work/b0/jobs/$GEN_JOB/out/nvs/gen $W/gen/gen
pip install -q trimesh
python3 scripts/mv/nvs_recon.py --gen $W/gen --shards $W/shards --index $W/index.parquet --lcd-gt $W/gt.npz \
  --mano-obj $W/MANO_UV_right.obj --n ${N:-80} --seeds ${SEEDS:-0} --conds "${CONDS:-}" --out $OUT/recon
