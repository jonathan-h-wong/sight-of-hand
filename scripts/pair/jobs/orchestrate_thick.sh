#!/bin/bash
# Thick-shell stage 1 chain (per part, no exchange), idempotent like orchestrate.sh. Re-run any time.
#   thicken the hand (pad 1.5) and object box-crop encodings (K-dilated stage 1 latents)
#   -> stage 1 retrain per part on them (STEPS, from the current box-crop LoRAs)
#   -> paired eval at init on the 390 eval frames (3 shards each): erode (stage 1 eroded K times before stage 2)
#      and direct (thick coordinates straight into stage 2); stage 2 = the current box-crop 512 LoRAs; plus direct2:
#      thick coordinates into a stage 2 retrained to prune (one-voxel dilated GT coordinates with probability 0.7, added
#      voxels trained to the empty latent; 3K steps from the current 512 LoRAs, independent of the stage 1 runs).
# Env: M (marker dir), K (1), STEPS (6000), DRY, ONCE.
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; T=s3://xray-hands/train/b0_dexycb_s0_v1
K=${K:-1}; TAG=thk$K
EH=$T/encoded_box_hand_p15; EO=$T/encoded_box_obj; EHT=${EH}_thick$K; EOT=${EO}_thick$K
M=${M:?marker dir}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*"; }
submit() {
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -e $M/$name ] && return 0
  [ -n "${DRY:-}" ] && { log "DRY submit $name on $gpus $*"; return 0; }
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$(bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@" 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; touch $M/$name; return 0; fi
  done
  log "no capacity for $name ($gpus); retry next round"; return 1
}
CHEAP="NVIDIA L40S|NVIDIA A100 80GB PCIe|NVIDIA A100-SXM4-80GB"
BIGGPUS="NVIDIA A100-SXM4-80GB|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3"
H100="NVIDIA H100 80GB HBM3|NVIDIA H200"
HAND_SS=$W/hbox15_ss64/out/ss64/lora_final_ema0.999.pt; HAND_512=$W/hbox15_512/out/shape512/lora_final_ema0.999.pt
OBJ_SS=$W/c1box_ss64/out/ss64/lora_final_ema0.999.pt; OBJ_512=$W/c1box_512/out/shape512/lora_final_ema0.999.pt
while true; do
  submit ${TAG}_conv_hand scripts/b0/jobs/thicken.sh "$CHEAP" 14400 250 SRC=$EH DEST=$EHT K=$K
  submit ${TAG}_conv_obj scripts/b0/jobs/thicken.sh "$CHEAP" 14400 250 SRC=$EO DEST=$EOT K=$K
  done_ ${TAG}_conv_hand && submit ${TAG}_hand_ss64 scripts/b0/jobs/train.sh "$BIGGPUS" 43200 300 STAGE=ss64 \
    STEPS=${STEPS:-6000} ENC=$EHT NSHARDS=3 RUN_NAME=${TAG}_hand_ss64 \
    "TRAIN_ARGS=--save-every 1000 --workers 12 --init-lora /workspace/init.pt" INIT_LORA=$HAND_SS
  done_ ${TAG}_conv_obj && submit ${TAG}_obj_ss64 scripts/b0/jobs/train.sh "$BIGGPUS" 43200 300 STAGE=ss64 \
    STEPS=${STEPS:-6000} ENC=$EOT NSHARDS=3 RUN_NAME=${TAG}_obj_ss64 \
    "TRAIN_ARGS=--save-every 1000 --workers 12 --init-lora /workspace/init.pt" INIT_LORA=$OBJ_SS
  for p in hand obj; do
    [ $p = hand ] && { E=$EH; I=$HAND_512; } || { E=$EO; I=$OBJ_512; }
    submit ${TAG}_${p}_512d scripts/b0/jobs/train.sh "$H100" 43200 300 STAGE=shape512 STEPS=3000 ENC=$E NSHARDS=3 \
      RUN_NAME=${TAG}_${p}_512d INIT_LORA=$I \
      "TRAIN_ARGS=--batch 16 --batch-split 4 --save-every 1000 --workers 12 --init-lora /workspace/init.pt --dilate-prob 0.7 --extra-target mean"
  done
  if done_ ${TAG}_hand_ss64 && done_ ${TAG}_obj_ss64; then
    HS=$W/${TAG}_hand_ss64/out/ss64/lora_final_ema0.999.pt; OS=$W/${TAG}_obj_ss64/out/ss64/lora_final_ema0.999.pt
    for i in 0 1 2; do
      submit ${TAG}_erode_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=${TAG}_erode HAND_PAD=1.5 \
        LORA_SS_HAND=$HS LORA_SS_OBJ=$OS LORA_512_HAND=$HAND_512 LORA_512_OBJ=$OBJ_512 \
        "EVAL_ARGS=--shard $i/3 --thick-k $K --erode $K"
      submit ${TAG}_direct_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=${TAG}_direct HAND_PAD=1.5 \
        LORA_SS_HAND=$HS LORA_SS_OBJ=$OS LORA_512_HAND=$HAND_512 LORA_512_OBJ=$OBJ_512 \
        "EVAL_ARGS=--shard $i/3 --thick-k $K"
    done
    if done_ ${TAG}_hand_512d && done_ ${TAG}_obj_512d; then
      for i in 0 1 2; do
        submit ${TAG}_direct2_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=${TAG}_direct2 HAND_PAD=1.5 \
          LORA_SS_HAND=$HS LORA_SS_OBJ=$OS LORA_512_HAND=$W/${TAG}_hand_512d/out/shape512/lora_final_ema0.999.pt \
          LORA_512_OBJ=$W/${TAG}_obj_512d/out/shape512/lora_final_ema0.999.pt "EVAL_ARGS=--shard $i/3 --thick-k $K"
      done
    fi
  fi
  for j in $(ls $M); do s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac; done
  n=0; for j in ${TAG}_erode_0 ${TAG}_erode_1 ${TAG}_erode_2 ${TAG}_direct2_0 ${TAG}_direct2_1 ${TAG}_direct2_2; do
    done_ $j && n=$((n+1)); done
  [ $n = 6 ] && { log "all thick evals done"; exit 0; }
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
