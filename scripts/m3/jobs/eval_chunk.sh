#!/bin/bash
# Quick E1 after an M3-real chunk (docs/m3_training_plan.md): paired eval (scripts/pair/jobs/eval_pair.sh, H100) on
# shard 0/3 of the E1 keys (DexYCB s0 val, prep_v1: v2 head boxes, obj_geo crops), exactly as pair_s0_eval_0, so rows
# join key by key with the DexYCB-only reference.
#   m3r_c<K>_e1      M3 pair at K*10K steps (EMA) + M3 stage 2 hand/obj (EMA, latest)
#   pair_s0_10k_e1   pair_s0 at 10K steps (EMA) + its stage 2 LoRAs (hbox15_512, c1box_512): a step-matched reference
#                    (submitted once; skip with NO_REF=1)
# The finished-run reference (pair_s0 at 20K) is pair_s0_eval_0. Usage: bash scripts/m3/jobs/eval_chunk.sh K
set -euo pipefail
cd "$(dirname "$0")/../../.."
K=$1; W=s3://xray-hands/work/b0/jobs
H100="NVIDIA H100 80GB HBM3|NVIDIA H200|NVIDIA H100 PCIe"
STEP=$(printf "%07d" $((K * 10000)))
CK=$W/m3r_pair/out/pair/ckpts/denoiser_ema0.999_step$STEP.pt
aws s3 ls $CK > /dev/null || CK=$W/m3r_pair/out/pair/pair_final_ema0.999.pt
sub() {  # job KEY=VAL...
  local job=$1; shift
  s=$(aws s3 cp --quiet $W/$job/status/STATE - 2>/dev/null || true)
  [ -n "$s" ] && { echo "$job is $s: not resubmitted"; return 0; }
  IFS='|' read -ra GL <<< "$H100"
  for g in "${GL[@]}"; do
    r=$(bash scripts/runpod/b0_submit.sh $job scripts/pair/jobs/eval_pair.sh "$g" 14400 150 "$@" 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then echo "$job on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  echo "no capacity for $job"; return 1
}
sub m3r_c${K}_e1 ROW=pair PAIR=$CK LORA_512_HAND=$W/m3r_hand_512/out/shape512_hand/lora_final_ema0.999.pt \
  LORA_512_OBJ=$W/m3r_obj_512/out/shape512_obj/lora_final_ema0.999.pt "EVAL_ARGS=--shard 0/3"
[ -n "${NO_REF:-}" ] || sub pair_s0_10k_e1 ROW=pair PAIR=$W/pair_s0/out/pair/ckpts/denoiser_ema0.999_step0010000.pt \
  LORA_512_HAND=$W/hbox15_512/out/shape512/lora_final_ema0.999.pt \
  LORA_512_OBJ=$W/c1box_512/out/shape512/lora_final_ema0.999.pt "EVAL_ARGS=--shard 0/3"
