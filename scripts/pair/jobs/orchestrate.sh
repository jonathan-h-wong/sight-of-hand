#!/bin/bash
# Paired Pixal3D run chain, idempotent (each step submits once: a marker in $M; job states from S3). Re-run any time.
#   boxes -> hand box-crop encode (val + 3 train shards, pad PAD)
#   [RETRAIN_HAND=1: hand LoRA retrain on the box crops, stage 1 (10K, from C1 hand) + stage 2 (3K, from C1 hand)]
#   [AMODAL=1: amodal token channels (GT masks, corrupted by CORRUPT px)]
#   -> pair_v1 (6K, hand slot = C1 hand or its retrain, object slot = C1-box) -> evals on H100, 3 shards each:
#      pinit (pair at init, no exchange: the step 1 baseline), pair (trained), pairx (trained, exchange off)
# Env: M (marker dir), PAD (1.5), RETRAIN_HAND, AMODAL, RUN (pair_v1), DRY=1 (print only), ONCE=1 (one round).
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; T=s3://xray-hands/train/b0_dexycb_s0_v1; P=s3://xray-hands/work/joint/prep_v1
PAD=${PAD:-1.5}; RUN=${RUN:-pair_v1}
EH=${EH:-$T/encoded_box_hand_p${PAD/./}}; BOXES=s3://xray-hands/work/pair/boxes; AMD=s3://xray-hands/work/pair/amodal_p${PAD/./}
M=${M:?marker dir}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*"; }
submit() {  # name script gpu-list deadline disk [KEY=VAL...]
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -e $M/$name ] && return 0
  [ -n "${DRY:-}" ] && { log "DRY submit $name on $gpus $*"; return 0; }
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$( (if [ -n "${LIGHT:-}" ]; then export BOOT=scripts/runpod/light_gpu_bootstrap.sh; fi
          bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@") 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; touch $M/$name; return 0; fi
  done
  log "no capacity for $name ($gpus); retry next round"; return 1
}
BIGGPUS="NVIDIA A100-SXM4-80GB|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3"
LIGHTGPUS="NVIDIA RTX A5000|NVIDIA RTX A4500|NVIDIA RTX 4000 Ada Generation|NVIDIA L40S"
H100="NVIDIA H100 80GB HBM3|NVIDIA H200"
C1_HAND_SS=$W/train_c1_hand_ss64/out/ss64/lora_final_ema0.999.pt
C1_HAND_512=$W/train_c1_hand_shape512/out/shape512/lora_final_ema0.999.pt
OBJ_SS=$W/c1box_ss64/out/ss64/lora_final_ema0.999.pt
OBJ_512=$W/c1box_512/out/shape512/lora_final_ema0.999.pt
HS=hbox${PAD/./}
while true; do
  # 0. box tables (local, once)
  if [ ! -e $M/boxes ] && [ -z "${DRY:-}" ]; then
    tmp=$(mktemp -d); aws s3 cp --quiet $P/meta_train.parquet $tmp/ && aws s3 cp --quiet $P/meta_val.parquet $tmp/ \
      && python3 scripts/pair/make_boxes.py --meta $tmp/meta_train.parquet $tmp/meta_val.parquet --part hand --out $tmp/b \
      && aws s3 cp --quiet --recursive $tmp/b $BOXES && touch $M/boxes && log "boxes uploaded to $BOXES"
    rm -rf $tmp
  fi
  # 1. hand box-crop encode
  if [ -e $M/boxes ]; then
    submit ${HS}_enc_val scripts/b0/jobs/encode.sh "$BIGGPUS" 14400 200 CROP=hand ENC=$EH CROP_BOXES=$BOXES SPLITS=val \
      "CROP_ARGS=--crop-pad $PAD"
    for i in 0 1 2; do
      submit ${HS}_enc_train_$i scripts/b0/jobs/encode.sh "$BIGGPUS" 14400 200 CROP=hand ENC=$EH CROP_BOXES=$BOXES \
        SPLITS=train SHARD=$i/3 "CROP_ARGS=--crop-pad $PAD" "TRAIN_ENC_ARGS=--res 512 --ss-from-dg"
    done
  fi
  ENC_DONE=""; done_ ${HS}_enc_val && done_ ${HS}_enc_train_0 && done_ ${HS}_enc_train_1 && done_ ${HS}_enc_train_2 && ENC_DONE=1
  # 2. optional hand LoRA retrain on the box crops (as C1-box for the object)
  HAND_SS=$C1_HAND_SS; HAND_512=$C1_HAND_512; HAND_READY=$ENC_DONE
  if [ -n "${RETRAIN_HAND:-}" ]; then
    HAND_SS=$W/${HS}_ss64/out/ss64/lora_final_ema0.999.pt; HAND_512=$W/${HS}_512/out/shape512/lora_final_ema0.999.pt
    if [ -n "$ENC_DONE" ]; then
      submit ${HS}_ss64 scripts/b0/jobs/train.sh "$BIGGPUS" 43200 300 STAGE=ss64 STEPS=10000 ENC=$EH NSHARDS=3 \
        RUN_NAME=${HS}_hand_ss64 "TRAIN_ARGS=--save-every 1000 --workers 12 --init-lora /workspace/init.pt" INIT_LORA=$C1_HAND_SS
      submit ${HS}_512 scripts/b0/jobs/train.sh "$H100" 43200 300 STAGE=shape512 STEPS=3000 ENC=$EH NSHARDS=3 \
        RUN_NAME=${HS}_hand_shape512 "TRAIN_ARGS=--batch 16 --batch-split 4 --save-every 1000 --workers 12 --init-lora /workspace/init.pt" \
        INIT_LORA=$C1_HAND_512
    fi
    HAND_READY=""; done_ ${HS}_ss64 && done_ ${HS}_512 && HAND_READY=1
  fi
  # 3. optional amodal channels
  AM_ARG=""; AM_READY=1
  if [ -n "${AMODAL:-}" ]; then
    AM_ARG="AMODAL=$AMD"; AM_READY=""
    [ -n "$ENC_DONE" ] && LIGHT=1 submit ${HS}_amodal scripts/pair/jobs/prep_amodal.sh "$LIGHTGPUS" 21600 150 EH=$EH DEST=$AMD \
      CORRUPT=${CORRUPT:-3}
    done_ ${HS}_amodal && AM_READY=1
  fi
  # 4. paired training
  if [ -n "$HAND_READY" ] && [ -n "$AM_READY" ]; then
    submit $RUN scripts/pair/jobs/train_pair.sh "$BIGGPUS" 43200 300 EH=$EH INIT_HAND=$HAND_SS INIT_OBJ=$OBJ_SS \
      STEPS=${STEPS:-6000} RUN_NAME=$RUN "BENCH_SPLITS=2 4 8" "TRAIN_ARGS=--workers 12" $AM_ARG
  fi
  # 5. evals (H100: stage 2)
  if [ -n "$HAND_READY" ]; then
    for i in 0 1 2; do
      submit ${RUN}_pinit_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=pinit HAND_PAD=$PAD \
        LORA_SS_HAND=$HAND_SS LORA_SS_OBJ=$OBJ_SS LORA_512_HAND=$HAND_512 LORA_512_OBJ=$OBJ_512 "EVAL_ARGS=--shard $i/3"
    done
  fi
  if done_ $RUN; then
    for i in 0 1 2; do
      submit ${RUN}_eval_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=pair HAND_PAD=$PAD $AM_ARG \
        PAIR=$W/$RUN/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$HAND_512 LORA_512_OBJ=$OBJ_512 "EVAL_ARGS=--shard $i/3"
      submit ${RUN}_evalx_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=pairx HAND_PAD=$PAD $AM_ARG \
        PAIR=$W/$RUN/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$HAND_512 LORA_512_OBJ=$OBJ_512 \
        "EVAL_ARGS=--shard $i/3 --no-exchange"
    done
  fi
  for j in $(ls $M); do s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac; done
  n=0; for p in pinit eval evalx; do for i in 0 1 2; do done_ ${RUN}_${p}_$i && n=$((n+1)); done; done
  [ $n = 9 ] && { log "all evals done"; exit 0; }
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
