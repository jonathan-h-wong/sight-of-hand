#!/usr/bin/env bash
# DexYCB aligned sensor depth for a key list (scripts/mv/extract_dexycb_depth.py) -> s3 DEST/<key>.png. CPU.
set -ex -o pipefail
W=/workspace
aws s3 cp --quiet ${KEYS:-s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/keys.txt} $W/keys.txt
python3 scripts/mv/extract_dexycb_depth.py --keys $W/keys.txt --raw s3://xray-hands/raw/dexycb --out $W/dep
ls $W/dep | wc -l
aws s3 sync --quiet $W/dep ${DEST:-s3://xray-hands/work/bench/lcd_v1/sensor_depth_v1}
