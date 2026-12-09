#!/bin/bash
# DexYCB common benchmark split (lcd_v1) chain for the paired model, idempotent: markers in $M, job states from S3.
#   bench_prep (boxes + crops for the split's test frames) -> prep copied under the val file names eval_pair.sh reads
#   -> bench_${RUN}_<shard> ($SHARDS: eval_pair.py on H100, every frame's meshes saved) -> bench_${RUN}_mano (MANO fits)
# Also starts HOISDF (sight-of-hand-eval scripts/bench/jobs/hoisdf.sh) once its verified test.zip is in S3.
# Env: M (marker dir), RUN (pair_v1), PAIR_CKPT (S3, default the run's final EMA), EVAL_REPO (sight-of-hand-eval).
#   H5 / O5: stage 2 (512) hand / object LoRAs (default hbox15_512 / c1box_512).
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; L=s3://xray-hands/work/bench/lcd_v1; SPLIT=s3://xray-hands/eval/dexycb/benchmarks/lcd_v1
RUN=${RUN:-pair_v1}; PAIR_CKPT=${PAIR_CKPT:-$W/$RUN/out/pair/pair_final_ema0.999.pt}
H5=${H5:-$W/hbox15_512/out/shape512/lora_final_ema0.999.pt}; O5=${O5:-$W/c1box_512/out/shape512/lora_final_ema0.999.pt}
EVAL_REPO=${EVAL_REPO:-/home/user/sight-of-hand-eval}
M=${M:?marker dir}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*"; }
submit() {  # name script gpu-list deadline disk [KEY=VAL...]; LIGHT=1 for the light bootstrap
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -e $M/$name ] && return 0
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$( (if [ -n "${LIGHT:-}" ]; then export BOOT=scripts/runpod/light_gpu_bootstrap.sh; fi
          bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@") 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; touch $M/$name; return 0; fi
  done
  log "no capacity for $name; retry next round"; return 1
}
H100="NVIDIA H100 80GB HBM3|NVIDIA H200"
# name:shard of eval_pair.py (keys[i::n]); shard 0/4 = 0/8 + 4/8, split after its pod hung twice in pipeline build
SHARDS=${SHARDS:-"0a:0/8 0b:4/8 1:1/4 2:2/4 3:3/4"}
CHEAP="NVIDIA L40S|NVIDIA RTX 6000 Ada Generation|NVIDIA A40|NVIDIA A100 80GB PCIe|NVIDIA GeForce RTX 4090"
[ -e $M/bench_prep ] || touch $M/bench_prep  # submitted by hand
while true; do
  if done_ bench_prep && [ ! -e $M/prep_as_val ]; then
    for f in meta obj_geo; do aws s3 cp --quiet $L/prep/${f}_test.parquet $L/prep_as_val/${f}_val.parquet; done
    touch $M/prep_as_val; log "prep copied as val"
  fi
  if [ -e $M/prep_as_val ]; then
    for sp in $SHARDS; do i=${sp%%:*}
      submit bench_${RUN}_$i scripts/pair/jobs/eval_pair.sh "$H100" 14400 150 ROW=$RUN HAND_PAD=1.5 PAIR=$PAIR_CKPT \
        LORA_512_HAND=$H5 LORA_512_OBJ=$O5 PREP=$L/prep_as_val KEYS=$SPLIT/keys.txt OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 "EVAL_ARGS=--shard ${sp#*:} --save-every 1 --no-pen"
    done
  fi
  nd=0; ns=0; for sp in $SHARDS; do ns=$((ns+1)); done_ bench_${RUN}_${sp%%:*} && nd=$((nd+1)); done
  if [ $nd = $ns ]; then
    R=""; for sp in $SHARDS; do R="$R $RUN=bench_${RUN}_${sp%%:*}/out/eval_$RUN"; done
    submit bench_${RUN}_mano scripts/pair/jobs/fit_mano_pair.sh "$CHEAP" 14400 100 "RUNS=$R" PREP=$L/prep_as_val FIT_ARGS=--fits-only
  fi
  if aws s3 ls s3://xray-hands/raw/hoisdf/test_verified.zip > /dev/null 2>&1 && [ -e $M/hoisdf_zip_ok ]; then
    LIGHT=1 submit bench_hoisdf $EVAL_REPO/scripts/bench/jobs/hoisdf.sh "$CHEAP" 14400 300 \
      EVAL_CODE=s3://xray-hands/work/bench/code_eval.tgz SPLIT=$SPLIT REPRO=2000
  fi
  for j in $(ls $M); do s=$(state $j); case "$s" in FAILED*) log "$j $s"; exit 1;; esac; done
  done_ bench_${RUN}_mano && { log "chain done"; exit 0; }
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
