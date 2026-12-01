#!/bin/bash
# Joint-flow run chain, idempotent (each step submits once: a marker in $M; job states from S3). Re-run any time.
#   prep -> encode (val + 3 train shards) -> C1-box stage 1 (10K, from C1) + stage 2 (3K, from C1) + hand phase 0
#   -> joint (from C1-box stage 1 @4K + phase 0) -> evals: rung a (C1-box @10K + HaMeR), d (joint), d without exchange
# Env: M (marker dir), GPU_BIG (A100), GPU_LIGHT (list), DRY=1 (print only).
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; P=s3://xray-hands/work/joint/prep_v1; E=s3://xray-hands/train/b0_dexycb_s0_v1/encoded_box_obj
M=${M:?marker dir}; mkdir -p $M
BIG=${GPU_BIG:-NVIDIA A100-SXM4-80GB}
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*"; }
submit() {  # name script gpu-list deadline disk [KEY=VAL...] ; light=1 for the light bootstrap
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
LIGHTGPUS="NVIDIA RTX A5000|NVIDIA RTX A4500|NVIDIA RTX 4000 Ada Generation|NVIDIA RTX 6000 Ada Generation|NVIDIA L40S"
BIGGPUS="$BIG|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3"
H100="NVIDIA H100 80GB HBM3|NVIDIA H200"  # the prebuilt NATTEN wheel (stage 2's NAF upsampler) has sm90 kernels only
C1W=$W
while true; do
  # 1. prep
  LIGHT=1 submit joint_prep scripts/joint/jobs/prep.sh "$LIGHTGPUS" 21600 200
  if done_ joint_prep; then
    # 2. encode object box crops (val with P1/P2, train in 3 shards; stage 1 target from the 1024 dual grid)
    submit jenc_val scripts/b0/jobs/encode.sh "$BIGGPUS" 14400 200 CROP=obj ENC=$E CROP_GEO=$P SPLITS=val \
      "CROP_ARGS=--crop-pad 1.5"
    for i in 0 1 2; do
      submit jenc_train_$i scripts/b0/jobs/encode.sh "$BIGGPUS" 14400 200 CROP=obj ENC=$E CROP_GEO=$P SPLITS=train \
        SHARD=$i/3 "CROP_ARGS=--crop-pad 1.5" "TRAIN_ENC_ARGS=--res 512 --ss-from-dg"
    done
    # 3. hand phase 0 (needs only the prep)
    LIGHT=1 submit joint_hand0 scripts/joint/jobs/hand.sh "$LIGHTGPUS" 21600 120 STEPS=20000
  fi
  if done_ jenc_train_0 && done_ jenc_train_1 && done_ jenc_train_2; then
    submit c1box_ss64 scripts/b0/jobs/train.sh "$BIGGPUS" 43200 300 STAGE=ss64 STEPS=10000 ENC=$E NSHARDS=3 \
      RUN_NAME=c1box_obj_ss64 "TRAIN_ARGS=--save-every 1000 --workers 12 --init-lora /workspace/init.pt" \
      INIT_LORA=$C1W/train_c1_obj_ss64/out/ss64/lora_final_ema0.999.pt
    submit c1box_512 scripts/b0/jobs/train.sh "$H100" 43200 300 STAGE=shape512 STEPS=3000 ENC=$E NSHARDS=3 \
      RUN_NAME=c1box_obj_shape512 "TRAIN_ARGS=--batch 16 --batch-split 4 --save-every 1000 --workers 12 --init-lora /workspace/init.pt" \
      INIT_LORA=$C1W/train_c1_obj_shape512/out/shape512/lora_final_ema0.999.pt
  fi
  # 4. joint, once C1-box stage 1 has its step-4000 EMA checkpoint and phase 0 is done
  CK=$W/c1box_ss64/out/ss64/ckpts/denoiser_ema0.999_step0004000.pt
  if done_ joint_hand0 && aws s3 ls $CK > /dev/null 2>&1; then
    submit joint_v1 scripts/joint/jobs/train_joint.sh "$BIGGPUS" 43200 300 STEPS=6000 RUN_NAME=joint_v1 \
      INIT_OBJ=$CK INIT_HAND=$W/joint_hand0/out/hand/hand_final.pt "BENCH_SPLITS=2 4" "TRAIN_ARGS=--workers 12"
  fi
  # 5. evals
  if done_ c1box_ss64 && done_ c1box_512; then
    for i in 0 1 2; do
      submit jeval_a_$i scripts/joint/jobs/eval_joint.sh "$H100" 10800 200 ROW=a \
        LORA_SS=$W/c1box_ss64/out/ss64/lora_final_ema0.999.pt LORA_512=$W/c1box_512/out/shape512/lora_final_ema0.999.pt \
        "EVAL_ARGS=--shard $i/3"
    done
  fi
  if done_ joint_v1 && done_ c1box_512; then
    for i in 0 1 2; do
      submit jeval_d_$i scripts/joint/jobs/eval_joint.sh "$H100" 10800 200 ROW=d LORA_SS=$CK \
        LORA_512=$W/c1box_512/out/shape512/lora_final_ema0.999.pt JOINT=$W/joint_v1/out/joint/joint_final_ema0.999.pt \
        "EVAL_ARGS=--shard $i/3"
      submit jeval_dx_$i scripts/joint/jobs/eval_joint.sh "$H100" 10800 200 ROW=d_noexch LORA_SS=$CK \
        LORA_512=$W/c1box_512/out/shape512/lora_final_ema0.999.pt JOINT=$W/joint_v1/out/joint/joint_final_ema0.999.pt \
        "EVAL_ARGS=--shard $i/3 --no-exchange"
    done
  fi
  # failures stop the chain (reported)
  for j in $(ls $M); do s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac; done
  n=0; for j in jeval_a_0 jeval_a_1 jeval_a_2 jeval_d_0 jeval_d_1 jeval_d_2 jeval_dx_0 jeval_dx_1 jeval_dx_2; do
    done_ $j && n=$((n+1)); done
  [ $n = 9 ] && { log "all evals done"; exit 0; }
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
