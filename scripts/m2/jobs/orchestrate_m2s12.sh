#!/bin/bash
# M2 stage 1 / 2 on the v2 scene renders (synth_scene_build.py), with deployed boxes, idempotent like
# orchestrate_m2.sh (job states from S3; re-run any time):
#   3. boxes      predict_boxes_m2.sh: the m2v2 synthetic prompted head + INSID3 prompts on every prompted frame
#                 (probability 0.3) -> boxes + meta; no GT boxes, no jitter
#   4. encode     hand and object box crops, pad 1.5 (encode.sh): val + ESHARDS train shards each
#   5. train      pair stage 1 from scratch (pair_s0 recipe: 20K steps, adapter LR 1e-3) and the two stage 2 (512)
#                 LoRAs from scratch (10K steps, batch 16 split 4), in parallel once the encodes are done
# Env: M (local log dir), DRY=1, ONCE=1, MIN_BALANCE (USD needed before step 5, default 160).
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; D=s3://xray-hands/train/m2_scene_v2; PR=s3://xray-hands/work/m2/prompted_v2
BX=s3://xray-hands/work/m2/boxes_v2; PREP=s3://xray-hands/work/m2/prep_v2
EH=$D/encoded_box_hand_p15; EO=$D/encoded_box_obj_p15
ESHARDS=${ESHARDS:-4}; M=${M:-/tmp/m2orch}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $M/orchestrate.log; }
balance() { python3 scripts/runpod/launch.py list | python3 -c "import json,sys; print(json.load(sys.stdin)['clientBalance'])"; }
submit() {  # name script gpu-list deadline disk [KEY=VAL...]; LIGHT=1: light bootstrap (no Pixal3D stack)
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -n "$(state $name)" ] && return 0
  [ -n "${DRY:-}" ] && { log "DRY submit $name on $gpus $*"; return 0; }
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$( (if [ -n "${LIGHT:-}" ]; then export BOOT=scripts/runpod/light_gpu_bootstrap.sh; fi
          CLOUD=${CLOUD:-ALL} bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@") 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      echo SUBMITTED | aws s3 cp --quiet - $W/$name/status/STATE
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  log "no capacity for $name ($gpus); retry next round"; return 1
}
LIGHTGPUS="NVIDIA L40S|NVIDIA RTX A6000|NVIDIA RTX A5000|NVIDIA RTX A4500"
BIGGPUS="NVIDIA A100-SXM4-80GB|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3"
H100="NVIDIA H100 80GB HBM3|NVIDIA H200|NVIDIA H100 PCIe"
while true; do
  # 3. deployed boxes
  LIGHT=1 submit m2v2_boxes scripts/m2/jobs/predict_boxes_m2.sh "$LIGHTGPUS" 14400 120 SRC=$PR DST=$BX
  # 4. encodes
  if done_ m2v2_boxes && aws s3 ls $BX/meta_train.parquet > /dev/null 2>&1; then
    CA="--crop-pad 1.5 --prefix train/m2_scene_v2 --crop-filters-only"
    for p in hand obj; do
      E=$EH; [ $p = obj ] && E=$EO
      submit m2v2_enc_${p}_val scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$E CROP_BOXES=$BX SPLITS=val "CROP_ARGS=$CA"
      for i in $(seq 0 $((ESHARDS - 1))); do
        submit m2v2_enc_${p}_$i scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$E CROP_BOXES=$BX SPLITS=train \
          SHARD=$i/$ESHARDS "CROP_ARGS=$CA" "TRAIN_ENC_ARGS=--res 512 --ss-from-dg"
      done
    done
  fi
  ENC=1; for p in hand obj; do for i in val $(seq 0 $((ESHARDS - 1))); do done_ m2v2_enc_${p}_$i || ENC=""; done; done
  # prep for train_pair: meta (boxes) and the object crop records under the names train_pair.sh reads
  if [ -n "$ENC" ] && ! aws s3 ls $PREP/obj_geo_val.parquet > /dev/null 2>&1; then
    t=$(mktemp -d); aws s3 cp --quiet --recursive $EO $t/eo --exclude "*.tar" --exclude "*.json"
    python3 - $t/eo $t/p <<'PY' && aws s3 cp --quiet $BX/meta_train.parquet $t/p/ && aws s3 cp --quiet $BX/meta_val.parquet $t/p/ \
      && aws s3 cp --quiet --recursive $t/p $PREP && log "prep written to $PREP"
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
  # 5. training: stage 1 (paired, from scratch) and stage 2 per part (from scratch), in parallel
  if [ -n "$ENC" ] && aws s3 ls $PREP/obj_geo_val.parquet > /dev/null 2>&1; then
    if [ -z "$(state m2v2_pair)" ] || [ -z "$(state m2v2_hand_512)" ] || [ -z "$(state m2v2_obj_512)" ]; then
      b=$(balance); if python3 -c "import sys; sys.exit(0 if float('$b') >= float('${MIN_BALANCE:-160}') else 1)"; then
        submit m2v2_pair scripts/pair/jobs/train_pair.sh "$H100|NVIDIA A100-SXM4-80GB" 129600 300 EH=$EH EO=$EO PREP=$PREP \
          NSHARDS=$ESHARDS STEPS=20000 RUN_NAME=m2v0_pair_scene "BENCH_SPLITS=2 4 8" "TRAIN_ARGS=--workers 12 --lr-adapter 1e-3"
        for p in hand obj; do
          E=$EH; [ $p = obj ] && E=$EO
          submit m2v2_${p}_512 scripts/b0/jobs/train.sh "$H100" 43200 300 STAGE=shape512 STEPS=10000 ENC=$E NSHARDS=$ESHARDS \
            RUN_NAME=m2v0_${p}_shape512_scene "TRAIN_ARGS=--batch 16 --batch-split 4 --save-every 1000 --workers 12"
        done
      else
        log "BLOCKED: RunPod balance \$$b < \$${MIN_BALANCE:-160} needed for stage 1 + stage 2; top up, then re-run"
      fi
    fi
  fi
  for j in m2v2_boxes m2v2_pair m2v2_hand_512 m2v2_obj_512 \
           $(for p in hand obj; do for i in val $(seq 0 $((ESHARDS - 1))); do echo m2v2_enc_${p}_$i; done; done); do
    s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac
  done
  if done_ m2v2_pair && done_ m2v2_hand_512 && done_ m2v2_obj_512; then log "M2 stage 1 / 2 (scene v2) done"; exit 0; fi
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
