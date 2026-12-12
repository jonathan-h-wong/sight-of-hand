#!/bin/bash
# M2 sim-to-real check on DexYCB (monitor only, never trained on): paired Pixal3D eval (eval_pair.sh, H100, 3 shards
# per row) on 300 DexYCB val frames that have INSID3 prompts (work/m2/eval_dexycb_v2/keys.txt). Object and hand
# crops are box crops at pad 1.5 from the meta boxes (OBJ_FROM_BOX), oracle depth and matte, as in training.
#   ref_head  pair_s0 + DexYCB-trained 512 LoRAs (hbox15_512, c1box_512), boxes from the m2v2 synthetic head
#             (the real-data reference on the same boxes; runs at once)
#   sim_head  m2v2_pair + m2v2_{hand,obj}_512 (all synthetic), boxes from the m2v2 synthetic head
#             (the end-to-end synthetic-only pipeline)
#   mix_s2    pair_s0 stage 1 + the m2v2 synthetic 512 LoRAs, synthetic-head boxes: stage 2's transfer alone
#             (runs once the two 512 LoRAs are done; not in the default ROWS)
#   sim_gtj   the same weights, boxes = prep_v1's (GT + jitter): separates the box gap from the reconstruction gap
# Env: M (local log dir), DRY=1, ONCE=1, ROWS (default "ref_head sim_head sim_gtj").
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; E=s3://xray-hands/work/m2/eval_dexycb_v2
M=${M:-/tmp/m2orch}; mkdir -p $M
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $M/orchestrate_eval.log; }
submit() {  # name script gpu-list deadline disk [KEY=VAL...]
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -n "$(state $name)" ] && return 0
  [ -n "${DRY:-}" ] && { log "DRY submit $name on $gpus $*"; return 0; }
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$(CLOUD=${CLOUD:-ALL} bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@" 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      echo SUBMITTED | aws s3 cp --quiet - $W/$name/status/STATE
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  log "no capacity for $name ($gpus); retry next round"; return 1
}
H100="NVIDIA H100 80GB HBM3|NVIDIA H200|NVIDIA H100 PCIe"
ROWS=${ROWS:-ref_head sim_head sim_gtj}
REF="PAIR=$W/pair_s0/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$W/hbox15_512/out/shape512/lora_final_ema0.999.pt \
LORA_512_OBJ=$W/c1box_512/out/shape512/lora_final_ema0.999.pt"
SIM="PAIR=$W/m2v2_pair/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$W/m2v2_hand_512/out/shape512/lora_final_ema0.999.pt \
LORA_512_OBJ=$W/m2v2_obj_512/out/shape512/lora_final_ema0.999.pt"
COMMON="KEYS=$E/keys.txt OBJ_FROM_BOX=1 HAND_PAD=1.5"
while true; do
  S2_READY=""; done_ m2v2_hand_512 && done_ m2v2_obj_512 && S2_READY=1
  SIM_READY=""; done_ m2v2_pair && done_ m2v2_hand_512 && done_ m2v2_obj_512 && SIM_READY=1
  for row in $ROWS; do
    case $row in
      ref_head) w=$REF; p=$E/head; ready=1;;
      sim_head) w=$SIM; p=$E/head; ready=$SIM_READY;;
      mix_s2)   w="PAIR=$W/pair_s0/out/pair/pair_final_ema0.999.pt ${SIM#PAIR=* }"; p=$E/head; ready=$S2_READY;;
      sim_gtj)  w=$SIM; p=$E/prepv1; ready=$SIM_READY;;
    esac
    [ -z "$ready" ] && continue
    for i in 0 1 2; do
      # word splitting of $w / $COMMON is intended (KEY=VAL args)
      submit m2ev_${row}_$i scripts/pair/jobs/eval_pair.sh "$H100" 14400 150 ROW=$row PREP=$p $COMMON $w \
        "EVAL_ARGS=--shard $i/3"
    done
  done
  n=0; t=0
  for row in $ROWS; do for i in 0 1 2; do
    t=$((t+1)); s=$(state m2ev_${row}_$i)
    case "$s" in DONE) n=$((n+1));; FAILED*|DEADLINE*) log "m2ev_${row}_$i $s"; exit 1;; esac
  done; done
  [ $n = $t ] && { log "all evals done"; exit 0; }
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
