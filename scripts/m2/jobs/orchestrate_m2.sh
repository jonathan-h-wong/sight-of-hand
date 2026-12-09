#!/bin/bash
# M2 v0 chain (synthetic only: ForeHOI's GraspXL renders), idempotent: a job is submitted once (its S3 status marks it),
# job states come from S3, so re-run any time, from any machine with the AWS and RunPod credentials.
#   0. data       scripts/m2/jobs/forehoi_build.sh parts (submitted by hand) -> forehoi_build.py --merge (here)
#   1. prompts    insid3_m2.sh: NPARTS train parts + 1 val part (composited renders, INSID3 masks, own-object refs)
#   2. head       train_prompted_m2.sh: the prompted amodal head from scratch -> jitter.json (M2 box errors)
#   3. boxes      make_boxes_m2.py (here) -> boxes + meta; crops = GT boxes with M2 box errors, pad 1.5
#   4. encode     hand and object box crops (encode.sh): val + ESHARDS train shards each
#   5. train      pair stage 1 from scratch (pair_s0 recipe: 20K steps, adapter LR 1e-3) and the two stage 2 (512)
#                 LoRAs from scratch (10K steps), all three in parallel once the encodes are done
# Env: M (local log dir), DRY=1, ONCE=1, MIN_BALANCE (USD needed on the RunPod account before step 5, default 160).
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; D=s3://xray-hands/train/m2_forehoi_v1; PR=s3://xray-hands/work/m2/prompted_v1
BX=s3://xray-hands/work/m2/boxes_v1; PREP=s3://xray-hands/work/m2/prep_v1
EH=$D/encoded_box_hand_p15; EO=$D/encoded_box_obj_p15
NPARTS=${NPARTS:-4}; ESHARDS=${ESHARDS:-4}; M=${M:-/tmp/m2orch}; mkdir -p $M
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
      # mark it submitted now (the pod overwrites this with RUNNING once it boots), so a slow start is not resubmitted
      echo SUBMITTED | aws s3 cp --quiet - $W/$name/status/STATE
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  log "no capacity for $name ($gpus); retry next round"; return 1
}
LIGHTGPUS="NVIDIA RTX A5000|NVIDIA RTX A4500|NVIDIA L40S|NVIDIA RTX 4000 Ada Generation|NVIDIA RTX A6000"
BIGGPUS="NVIDIA A100-SXM4-80GB|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3"
H100="NVIDIA H100 80GB HBM3|NVIDIA H200|NVIDIA H100 PCIe"
while true; do
  # 0. merged index (after every build part)
  if ! aws s3 ls $D/index.parquet > /dev/null 2>&1; then
    if done_ m2fh_build_0 && done_ m2fh_build_1; then
      PYTHONPATH=$PWD python3 scripts/m2/forehoi_build.py --out $D --merge > $M/merge.log 2>&1 && log "index merged" \
        || { log "merge failed"; tail -5 $M/merge.log; exit 1; }
    fi
  fi
  # 1. INSID3 prompts
  if aws s3 ls $D/index.parquet > /dev/null 2>&1; then
    for i in $(seq 0 $((NPARTS - 1))); do
      LIGHT=1 submit m2v0_ins_train_$i scripts/m2/jobs/insid3_m2.sh "$LIGHTGPUS" 28800 80 SPLIT=train PART=$i NPARTS=$NPARTS
    done
    LIGHT=1 submit m2v0_ins_val scripts/m2/jobs/insid3_m2.sh "$LIGHTGPUS" 28800 80 SPLIT=val PART=0 NPARTS=1 MAX_FRAMES=1500
  fi
  INS=1; for i in $(seq 0 $((NPARTS - 1))) val; do j=m2v0_ins_train_$i; [ $i = val ] && j=m2v0_ins_val; done_ $j || INS=""; done
  # 2. head
  [ -n "$INS" ] && LIGHT=1 submit m2v0_prompted scripts/m2/jobs/train_prompted_m2.sh "$LIGHTGPUS" 28800 120
  # 3. boxes + meta (local)
  if done_ m2v0_prompted && ! aws s3 ls $BX/meta_train.parquet > /dev/null 2>&1; then
    t=$(mktemp -d); aws s3 cp --quiet $D/index.parquet $t/ && aws s3 cp --quiet $W/m2v0_prompted/out/jitter.json $t/ \
      && python3 scripts/m2/make_boxes_m2.py --index $t/index.parquet --jitter $t/jitter.json --out $t/b > $M/boxes.log 2>&1 \
      && aws s3 cp --quiet --recursive $t/b $BX && log "boxes uploaded: $(tail -1 $M/boxes.log)"
    rm -rf $t
  fi
  # 4. encodes
  if aws s3 ls $BX/meta_train.parquet > /dev/null 2>&1; then
    CA="--crop-pad 1.5 --prefix train/m2_forehoi_v1 --crop-filters-only"
    for p in hand obj; do
      E=$EH; [ $p = obj ] && E=$EO
      submit m2v0_enc_${p}_val scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$E CROP_BOXES=$BX SPLITS=val "CROP_ARGS=$CA"
      for i in $(seq 0 $((ESHARDS - 1))); do
        submit m2v0_enc_${p}_$i scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$E CROP_BOXES=$BX SPLITS=train \
          SHARD=$i/$ESHARDS "CROP_ARGS=$CA" "TRAIN_ENC_ARGS=--res 512 --ss-from-dg"
      done
    done
  fi
  ENC=1; for p in hand obj; do for i in val $(seq 0 $((ESHARDS - 1))); do done_ m2v0_enc_${p}_$i || ENC=""; done; done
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
    rm -rf $t
  fi
  # 5. training: stage 1 (paired, from scratch) and stage 2 per part (from scratch), in parallel
  if [ -n "$ENC" ] && aws s3 ls $PREP/obj_geo_val.parquet > /dev/null 2>&1; then
    if [ -z "$(state m2v0_pair)" ] || [ -z "$(state m2v0_hand_512)" ] || [ -z "$(state m2v0_obj_512)" ]; then
      b=$(balance); if python3 -c "import sys; sys.exit(0 if float('$b') >= float('${MIN_BALANCE:-160}') else 1)"; then
        submit m2v0_pair scripts/pair/jobs/train_pair.sh "$H100|NVIDIA A100-SXM4-80GB" 129600 300 EH=$EH EO=$EO PREP=$PREP \
          NSHARDS=$ESHARDS STEPS=20000 RUN_NAME=m2v0_pair "BENCH_SPLITS=2 4 8" "TRAIN_ARGS=--workers 12 --lr-adapter 1e-3"
        for p in hand obj; do
          E=$EH; [ $p = obj ] && E=$EO
          submit m2v0_${p}_512 scripts/b0/jobs/train.sh "$H100" 43200 300 STAGE=shape512 STEPS=10000 ENC=$E NSHARDS=$ESHARDS \
            RUN_NAME=m2v0_${p}_shape512 "TRAIN_ARGS=--batch 16 --batch-split 4 --save-every 1000 --workers 12"
        done
      else
        log "BLOCKED: RunPod balance \$$b < \$${MIN_BALANCE:-160} needed for stage 1 + stage 2; top up, then re-run"
      fi
    fi
  fi
  for j in m2v0_ins_val m2v0_prompted m2v0_pair m2v0_hand_512 m2v0_obj_512 \
           $(for i in $(seq 0 $((NPARTS - 1))); do echo m2v0_ins_train_$i; done) \
           $(for p in hand obj; do for i in val $(seq 0 $((ESHARDS - 1))); do echo m2v0_enc_${p}_$i; done; done); do
    s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac
  done
  if done_ m2v0_pair && done_ m2v0_hand_512 && done_ m2v0_obj_512; then log "M2 v0 training done"; exit 0; fi
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
