#!/bin/bash
# M3-real data phase (docs/m3_training_plan.md), idempotent (job states from S3; re-run any time):
#   1. builds     scripts/m3/jobs/build.sh per dataset on CPU pods (submitted by hand: the account's CPU quota fits two)
#   2. boxes      make_boxes_m3.py: GT boxes + empirical deployed-box error -> work/m3/boxes_<ds>_v1/
#   3. encode     hand and object box crops, pad 1.5 (scripts/b0/jobs/encode.sh): val + N train shards per dataset
#   4. prep       obj_geo_<split>.parquet from the object encode's crop records, next to the box meta
#   5. smoke      G2 (SMOKE=1): 200-step mixed stage 1 + stage 2 with a resume at 100 (scripts/m3/jobs/smoke.sh)
# Training chunks are never started here: each one is approved and launched separately (scripts/m3/jobs/chunk.sh).
# Env: M (local log dir), DRY=1, ONCE=1, MIN_BALANCE (USD needed before step 3, default 40), DATASETS.
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; T=s3://xray-hands/train; WM=s3://xray-hands/work/m3
DATASETS=${DATASETS:-"ho3d arctic hoi4d"}
declare -A NSH=([ho3d]=2 [arctic]=4 [hoi4d]=3)
M=${M:-/tmp/m3orch}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $M/orchestrate.log; }
balance() { python3 scripts/runpod/launch.py list | python3 -c "import json,sys; print(json.load(sys.stdin)['clientBalance'])"; }
submit() {  # name script gpu-list deadline disk [KEY=VAL...]
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -n "$(state $name)" ] && return 0
  [ -n "${DRY:-}" ] && { log "DRY submit $name on $gpus $*"; return 0; }
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$(CLOUD=${CLOUD:-ALL} bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@" 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      echo SUBMITTED | aws s3 cp --quiet - $W/$name/status/STATE
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  log "no capacity for $name ($gpus); retry next round"; return 1
}
BIGGPUS="NVIDIA A100-SXM4-80GB|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3|NVIDIA H100 PCIe|NVIDIA H100 NVL|NVIDIA H200"
while true; do
  ALL=1
  for ds in $DATASETS; do
    D=$T/m3_${ds}_v1; BX=$WM/boxes_${ds}_v1; N=${NSH[$ds]}
    EH=$D/encoded_box_hand_p15; EO=$D/encoded_box_obj_p15
    # 1-2. build done -> boxes
    if ! aws s3 ls $D/index.parquet > /dev/null 2>&1; then ALL=""; continue; fi
    if ! aws s3 ls $BX/meta_train.parquet > /dev/null 2>&1; then
      [ -n "${DRY:-}" ] && log "DRY boxes $ds" || { python3 scripts/m3/make_boxes_m3.py --prefix train/m3_${ds}_v1 --out $BX \
        >> $M/boxes_$ds.log 2>&1 && log "boxes $ds written"; }
    fi
    # 3. encodes
    b=$(balance)
    if python3 -c "import sys; sys.exit(0 if float('$b') >= float('${MIN_BALANCE:-40}') else 1)"; then
      CA="--crop-pad 1.5 --prefix train/m3_${ds}_v1 --crop-filters-only"
      for p in hand obj; do
        E=$EH; [ $p = obj ] && E=$EO
        submit m3_enc_${ds}_${p}_val scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$E CROP_BOXES=$BX SPLITS=val \
          "CROP_ARGS=$CA"
        for i in $(seq 0 $((N - 1))); do
          submit m3_enc_${ds}_${p}_$i scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$E CROP_BOXES=$BX SPLITS=train \
            SHARD=$i/$N "CROP_ARGS=$CA" "TRAIN_ENC_ARGS=--res 512 --ss-from-dg"
        done
      done
    else
      log "BLOCKED: balance \$$b < \$${MIN_BALANCE:-40} for the $ds encodes"
    fi
    ENC=1; for p in hand obj; do for i in val $(seq 0 $((N - 1))); do done_ m3_enc_${ds}_${p}_$i || ENC=""; done; done
    # 4. prep: the object crop records under the names train_pair reads, next to the box meta
    if [ -n "$ENC" ] && ! aws s3 ls $BX/obj_geo_val.parquet > /dev/null 2>&1; then
      t=$(mktemp -d); aws s3 cp --quiet --recursive $EO $t/eo --exclude "*" --include "crop_geo_*.parquet"
      python3 - $t/eo $t/p <<'PY' && aws s3 cp --quiet --recursive $t/p $BX && log "prep $ds written to $BX"
import glob, os, sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for s in ("train", "val"):
    fs = sorted(glob.glob(f"{src}/crop_geo_{s}*.parquet"))
    pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates("key").to_parquet(f"{dst}/obj_geo_{s}.parquet")
    print(s, len(fs))
PY
      rm -rf "${t:?}"
    fi
    aws s3 ls $BX/obj_geo_val.parquet > /dev/null 2>&1 || ALL=""
    for j in $(for p in hand obj; do for i in val $(seq 0 $((N - 1))); do echo m3_enc_${ds}_${p}_$i; done; done); do
      s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac
    done
  done
  if [ -n "$ALL" ]; then
    log "M3 data ready (builds, boxes, encodes, prep)"
    if [ -n "${SMOKE:-}" ]; then
      submit m3_smoke scripts/m3/jobs/smoke.sh "NVIDIA H100 80GB HBM3|NVIDIA A100-SXM4-80GB|NVIDIA H100 PCIe" 10800 300
      s=$(state m3_smoke); case "$s" in DONE) log "G2 smoke done"; exit 0;; FAILED*|DEADLINE*) log "m3_smoke $s"; exit 1;; esac
    else
      exit 0
    fi
  fi
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
