#!/bin/bash
# Paired vs per-part stage 2 on DexYCB, step-matched (both see the same samples per part: 16 per step per part), same
# stage 1 (pair_s0 at 20K), quick E1 = shard 0/3 of the E1 keys (prep_v1 boxes and crops), as pair_s0_eval_0:
#   p512_dex_<S>_e1   paired stage 2 (pair512_dex at S steps, EMA); ALSO_XOFF=1 adds its exchange-off row
#   s2pp_dex_<S>_e1   per-part stage 2 (hbox15_512 + c1box_512 at S steps, EMA); skip with NO_PP=1
# Usage: bash scripts/pair/jobs/eval_s2_dex.sh S   (S in 1000 2000 3000)
# RUN=pair512_dexw (another paired run; its job is p512_<RUN suffix>_<S>_e1, e.g. p512_dexw_2000_e1)
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=$1; W=s3://xray-hands/work/b0/jobs; ST=$(printf "%07d" $S)
H100="NVIDIA H100 80GB HBM3|NVIDIA H200|NVIDIA H100 PCIe"
S1=$W/pair_s0/out/pair/pair_final_ema0.999.pt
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
RUN=${RUN:-pair512_dex}; TAG=${RUN#pair512_}
P512=$W/$RUN/out/pair512/ckpts/denoiser_ema0.999_step$ST.pt
aws s3 ls $P512 > /dev/null || P512=$W/$RUN/out/pair512/pair512_final_ema0.999.pt
sub p512_${TAG}_${S}_e1 ROW=pair512 PAIR=$S1 PAIR_512=$P512 ${ALSO_XOFF:+ALSO_XOFF=1} "EVAL_ARGS=--shard 0/3"
[ -n "${NO_PP:-}" ] || sub s2pp_dex_${S}_e1 ROW=pair PAIR=$S1 \
  LORA_512_HAND=$W/hbox15_512/out/shape512/ckpts/denoiser_ema0.999_step$ST.pt \
  LORA_512_OBJ=$W/c1box_512/out/shape512/ckpts/denoiser_ema0.999_step$ST.pt "EVAL_ARGS=--shard 0/3"
