#!/bin/bash
# Launch one M3-real training chunk (docs/m3_training_plan.md): stage 1 pair +PAIR_STEP steps, stage 2 hand / obj
# +S2_STEP steps each, all resuming from the previous chunk (same job names; train_m3.sh). Run once per approved chunk:
#   bash scripts/m3/jobs/chunk.sh 1           # chunk 1: pair to 10K, stage 2 to 5K each
#   bash scripts/m3/jobs/chunk.sh 3 final     # the last chunk ends with the linear decay to 0 (DECAY over its steps)
# Env: PAIR_STEP (10000), S2_STEP (5000), MIX, SOURCES, RUN (m3r), ONLY ("pair s2_hand s2_obj").
set -euo pipefail
cd "$(dirname "$0")/../../.."
K=$1; FINAL=${2:-}
PS=${PAIR_STEP:-10000}; SS=${S2_STEP:-5000}; RUN=${RUN:-m3r}
H100="NVIDIA H100 80GB HBM3|NVIDIA H200|NVIDIA H100 PCIe"
W=s3://xray-hands/work/b0/jobs
go() {  # job mode part steps prev_steps
  local job=$1 mode=$2 part=$3 st=$4 prev=$5 env=()
  env=(MODE=$mode STEPS=$st RUN_NAME=$job)
  [ -n "$part" ] && env+=(PART=$part)
  [ -n "${MIX:-}" ] && env+=("MIX=$MIX")
  [ -n "${SOURCES:-}" ] && env+=("SOURCES=$SOURCES")
  [ -n "$FINAL" ] && env+=(DECAY_START=$prev DECAY_STEPS=$((st - prev)))
  s=$(aws s3 cp --quiet $W/$job/status/STATE - 2>/dev/null || true)
  case "$s" in RUNNING|SUBMITTED) echo "$job is $s: not resubmitted"; return 0;; esac
  IFS='|' read -ra GL <<< "$H100"
  for g in "${GL[@]}"; do
    r=$(bash scripts/runpod/b0_submit.sh $job scripts/m3/jobs/train_m3.sh "$g" 172800 300 "${env[@]}" 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then echo "$job -> $st on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  echo "no capacity for $job"; return 1
}
for j in ${ONLY:-pair s2_hand s2_obj}; do
  case $j in
    pair) go ${RUN}_pair pair "" $((K * PS)) $(((K - 1) * PS)) ;;
    s2_hand) go ${RUN}_hand_512 s2 hand $((K * SS)) $(((K - 1) * SS)) ;;
    s2_obj) go ${RUN}_obj_512 s2 obj $((K * SS)) $(((K - 1) * SS)) ;;
  esac
done
