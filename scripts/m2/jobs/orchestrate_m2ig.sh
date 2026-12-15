#!/bin/bash
# M2 Infinigen head chain (ig1): rooms (infinigen_rooms.sh, CPU pod, submitted by hand) -> m2ig_build_{train_0..N-1,val}
# (infinigen_scene.sh, GPU) -> merge -> INSID3 (AS_IS) -> m2v0_ig1 prompted head. Stops after the head; Stage 1 / 2
# (orchestrate_m2s12.sh) is a separate, approved step. Idempotent: job states from S3, re-run any time (ONCE=1: one round).
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; D=s3://xray-hands/train/m2_scene_ig1; PR=s3://xray-hands/work/m2/prompted_ig1
ROOMS=s3://xray-hands/work/m2/infinigen/rooms_v1
NB=${NB:-3}; NPARTS=${NPARTS:-3}; M=${M:-/tmp/m2orch_ig}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $M/orchestrate.log; }
submit() {
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -n "$(state $name)" ] && return 0
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$( (export BOOT=scripts/runpod/light_gpu_bootstrap.sh MIN_VCPU=${MIN_VCPU:-16} MIN_MEM=${MIN_MEM:-60}
          CLOUD=${CLOUD:-ALL} bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@") 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      echo SUBMITTED | aws s3 cp --quiet - $W/$name/status/STATE
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  log "no capacity for $name; retry next round"; return 1
}
RENDER="NVIDIA L40S|NVIDIA A40|NVIDIA RTX A6000|NVIDIA L40|NVIDIA RTX 6000 Ada Generation"
LIGHT="NVIDIA L40S|NVIDIA RTX A6000|NVIDIA A40|NVIDIA RTX A5000|NVIDIA RTX A4500|NVIDIA RTX 4000 Ada Generation"
BUILDS="$(seq -f 'm2ig_build_train_%g' 0 $((NB - 1))) m2ig_build_val"
while true; do
  NR=$(aws s3 ls $ROOMS/train/ 2>/dev/null | grep -c '\.blend$'); NV=$(aws s3 ls $ROOMS/val/ 2>/dev/null | grep -c '\.blend$')
  if [ "$NR" -ge "${MIN_ROOMS:-100}" ] || done_ m2_ig_rooms; then
    for i in $(seq 0 $((NB - 1))); do
      submit m2ig_build_train_$i scripts/m2/jobs/infinigen_scene.sh "$RENDER" 43200 120 SPLIT=train PART=$i/$NB TAG=tr$i \
        WORKERS=${WORKERS:-6} SAMPLES=${SAMPLES:-64}
    done
  fi
  [ "$NV" -ge 10 ] && submit m2ig_build_val scripts/m2/jobs/infinigen_scene.sh "$RENDER" 43200 120 SPLIT=val PART=0/1 TAG=va \
    WORKERS=${WORKERS:-6} SAMPLES=${SAMPLES:-64}
  ALL=1; for j in $BUILDS; do done_ $j || ALL=""; done
  if [ -n "$ALL" ] && ! aws s3 ls $D/index.parquet > /dev/null 2>&1; then
    PYTHONPATH=$PWD python3 scripts/m2/synth_scene_build.py --out $D --merge > $M/merge.log 2>&1 && log "ig1 index merged" \
      || { log "ig1 merge failed"; tail -5 $M/merge.log; exit 1; }
  fi
  if aws s3 ls $D/index.parquet > /dev/null 2>&1; then
    for i in $(seq 0 $((NPARTS - 1))); do
      submit m2ig_ins_train_$i scripts/m2/jobs/insid3_m2.sh "$LIGHT" 28800 80 SRC=$D DST=$PR AS_IS=1 SPLIT=train PART=$i NPARTS=$NPARTS
    done
    submit m2ig_ins_val scripts/m2/jobs/insid3_m2.sh "$LIGHT" 28800 80 SRC=$D DST=$PR AS_IS=1 SPLIT=val PART=0 NPARTS=1 MAX_FRAMES=1500
  fi
  INS=1; for j in $(seq -f "m2ig_ins_train_%g" 0 $((NPARTS - 1))) m2ig_ins_val; do done_ $j || INS=""; done
  [ -n "$INS" ] && submit m2ig_prompted scripts/m2/jobs/train_prompted_m2.sh "$LIGHT" 28800 120 SRC=$PR RUN_NAME=m2v0_ig1_prompted_amodal
  for j in $BUILDS m2ig_ins_val m2ig_prompted $(seq -f "m2ig_ins_train_%g" 0 $((NPARTS - 1))); do
    s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac
  done
  if done_ m2ig_prompted; then log "ig1 head done"; exit 0; fi
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
