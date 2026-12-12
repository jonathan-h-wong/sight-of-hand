#!/bin/bash
# M2 head v2 chain on the scene re-renders (synth_scene_build.py), idempotent like orchestrate_m2.sh:
#   0. data    m2sc_build_{0,1} (train+val; both hung at the end, train rebuilt with --recover p0,p1) and
#              m2sc_build_val (val re-render, tag p2), submitted by hand -> synth_scene_build.py --merge (here)
#   1. prompts insid3_m2.sh with AS_IS=1 (frames used as rendered): NPARTS train parts + 1 val part
#   2. head    train_prompted_m2.sh -> m2v2_prompted (gate: DexYCB box IoU near v2's 0.81 / 0.78)
# Stops after the head: boxes, encodes and stage 1 / 2 wait for a look at the head.
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; D=s3://xray-hands/train/m2_scene_v2; PR=s3://xray-hands/work/m2/prompted_v2
NPARTS=${NPARTS:-4}; M=${M:-/tmp/m2orch}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $M/orchestrate.log; }
submit() {
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -n "$(state $name)" ] && return 0
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$( (export BOOT=scripts/runpod/light_gpu_bootstrap.sh; CLOUD=${CLOUD:-ALL} bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@") 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      echo SUBMITTED | aws s3 cp --quiet - $W/$name/status/STATE
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  log "no capacity for $name; retry next round"; return 1
}
LIGHT="NVIDIA L40S|NVIDIA RTX A6000|NVIDIA RTX A5000|NVIDIA RTX A4500|NVIDIA RTX 4000 Ada Generation|NVIDIA RTX A6000"
while true; do
  if ! aws s3 ls $D/index.parquet > /dev/null 2>&1 && done_ m2sc_build_val && aws s3 ls $D/parts/clips_p0.parquet > /dev/null 2>&1 \
      && aws s3 ls $D/parts/clips_p1.parquet > /dev/null 2>&1; then
    PYTHONPATH=$PWD python3 scripts/m2/synth_scene_build.py --out $D --merge > $M/merge_v2.log 2>&1 && log "v2 index merged" \
      || { log "v2 merge failed"; tail -5 $M/merge_v2.log; exit 1; }
  fi
  if aws s3 ls $D/index.parquet > /dev/null 2>&1; then
    for i in $(seq 0 $((NPARTS - 1))); do
      submit m2v2_ins_train_$i scripts/m2/jobs/insid3_m2.sh "$LIGHT" 28800 80 SRC=$D DST=$PR AS_IS=1 SPLIT=train PART=$i NPARTS=$NPARTS
    done
    submit m2v2_ins_val scripts/m2/jobs/insid3_m2.sh "$LIGHT" 28800 80 SRC=$D DST=$PR AS_IS=1 SPLIT=val PART=0 NPARTS=1 MAX_FRAMES=1500
  fi
  INS=1; for j in $(seq -f "m2v2_ins_train_%g" 0 $((NPARTS - 1))) m2v2_ins_val; do done_ $j || INS=""; done
  [ -n "$INS" ] && submit m2v2_prompted scripts/m2/jobs/train_prompted_m2.sh "$LIGHT" 28800 120 SRC=$PR RUN_NAME=m2v2_prompted_amodal
  for j in m2sc_build_val m2v2_ins_val m2v2_prompted $(seq -f "m2v2_ins_train_%g" 0 $((NPARTS - 1))); do
    s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac
  done
  if done_ m2v2_prompted; then log "m2v2 head done"; exit 0; fi
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
