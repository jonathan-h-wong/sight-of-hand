#!/bin/bash
# Deep supervision run chain (pair_v1 recipe + auxiliary signed-distance head), idempotent: markers in $M, job states
# from S3. Re-run any time; ONCE=1 does one round.
#   prep_sdf_p15 (targets) -> $RUN (6K, same init / settings as pair_v1, --sdf-weight $SDF_W at block $SDF_BLOCK;
#   a deadline resubmits the same job, which resumes from its last checkpoint) -> evals on H100, 3 shards each:
#   pair_ds (exchange on), pair_dsx (off) -> MANO surface fits (pair_v1 vs $RUN, L40S). Also pair_v1c: pair_v1
#   re-evaluated with the contact-region scores.
# Env: M (marker dir), RUN (pair_ds1), SDF_W (0.05), SDF_BLOCK (15), DRY=1.
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; T=s3://xray-hands/train/b0_dexycb_s0_v1
RUN=${RUN:-pair_ds1}; SDF_W=${SDF_W:-0.05}; SDF_BLOCK=${SDF_BLOCK:-15}
EH=$T/encoded_box_hand_p15; SDF=s3://xray-hands/work/pair/sdf_p15
HS=$W/hbox15_ss64/out/ss64/lora_final_ema0.999.pt; H5=$W/hbox15_512/out/shape512/lora_final_ema0.999.pt
OS=$W/c1box_ss64/out/ss64/lora_final_ema0.999.pt; O5=$W/c1box_512/out/shape512/lora_final_ema0.999.pt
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
    r=$(bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@" 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; touch $M/$name; return 0; fi
  done
  log "no capacity for $name ($gpus); retry next round"; return 1
}
BIGGPUS="NVIDIA A100-SXM4-80GB|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3"
H100="NVIDIA H100 80GB HBM3|NVIDIA H200"
CHEAP="NVIDIA L40S|NVIDIA A100 80GB PCIe|NVIDIA A100-SXM4-80GB"
[ -e $M/prep_sdf_p15 ] || touch $M/prep_sdf_p15  # submitted by hand
while true; do
  # pair_v1 re-eval with the contact-region scores (added after its first evals), same settings as before
  for i in 0 2; do
    submit pair_v1c_eval_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=pair_v1c HAND_PAD=1.5 \
      PAIR=$W/pair_v1/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$H5 LORA_512_OBJ=$O5 "EVAL_ARGS=--shard $i/3"
  done
  # shard 1/3 hung twice before its first frame: as halves 1/6 and 4/6 (the same keys), with per-frame traces
  for h in 1 4; do
    submit pair_v1c_eval_1_$h scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=pair_v1c HAND_PAD=1.5 \
      PAIR=$W/pair_v1/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$H5 LORA_512_OBJ=$O5 "EVAL_ARGS=--shard $h/6"
  done
  if done_ prep_sdf_p15; then
    s=$(state $RUN)
    if [ -e $M/$RUN ] && [[ "$s" == DEADLINE* ]]; then  # resume: same job name, its checkpoints are on S3
      n=$(ls $M | grep -c "^${RUN}_resume") ; if [ $n -lt 3 ]; then rm $M/$RUN; touch $M/${RUN}_resume$n; log "$RUN hit its deadline: resubmitting (resume $n)"; fi
    fi
    submit $RUN scripts/pair/jobs/train_pair.sh "$BIGGPUS" 57600 300 EH=$EH INIT_HAND=$HS INIT_OBJ=$OS SDF=$SDF \
      STEPS=6000 RUN_NAME=$RUN "TRAIN_ARGS=--workers 12 --batch-split 4 --sdf-weight $SDF_W --sdf-block $SDF_BLOCK"
  fi
  if done_ $RUN; then
    for i in 0 1 2; do
      submit ${RUN}_eval_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=$RUN HAND_PAD=1.5 \
        PAIR=$W/$RUN/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$H5 LORA_512_OBJ=$O5 "EVAL_ARGS=--shard $i/3"
      submit ${RUN}_evalx_$i scripts/pair/jobs/eval_pair.sh "$H100" 10800 150 ROW=${RUN}x HAND_PAD=1.5 \
        PAIR=$W/$RUN/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$H5 LORA_512_OBJ=$O5 \
        "EVAL_ARGS=--shard $i/3 --no-exchange"
    done
  fi
  ne=0; for p in eval evalx; do for i in 0 1 2; do s=$(state ${RUN}_${p}_$i); [ "$s" = DONE ] || [[ "$s" == DEADLINE* ]] && ne=$((ne+1)); done; done
  if [ $ne = 6 ]; then
    R="pair=pair_v1_eval_0/out/eval_pair pair=pair_v1_eval_1/out/eval_pair pair=pair_v1_eval_2/out/eval_pair"
    for i in 0 1 2; do R="$R $RUN=${RUN}_eval_$i/out/eval_$RUN"; done
    submit ${RUN}_mano scripts/pair/jobs/fit_mano_pair.sh "$CHEAP" 14400 100 "RUNS=$R"
  fi
  for j in $(ls $M); do s=$(state $j); case "$s" in FAILED*) log "$j $s"; exit 1;; esac; done
  done_ ${RUN}_mano && { log "chain done"; exit 0; }
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
