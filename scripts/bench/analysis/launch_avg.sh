#!/usr/bin/env bash
# Launch the rho-avg evals: DexYCB lcd_v1 (6 shards) + M3 held-out + OakInk (3 shards each); retries until placed.
cd /home/user/sight-of-hand; J=s3://xray-hands/work/b0/jobs
M="PAIR=$J/m3r_pair/out/pair/ckpts/denoiser_ema0.999_step0030000.pt LORA_512_HAND=$J/m3r_hand_512/out/shape512_hand/lora_final_ema0.999.pt LORA_512_OBJ=$J/m3r_obj_512/out/shape512_obj/lora_final_ema0.999.pt RHO_HEAD=$J/rho_m3_v2b/out/rho/rho_head.pt OBJ_DEPTHS=learned"
GP=("NVIDIA H100 80GB HBM3" "NVIDIA H100 NVL" "NVIDIA H100 PCIe" "NVIDIA L40S" "NVIDIA RTX 6000 Ada Generation")
go() { n=$1; s=$2; shift 2; [ -n "$(aws s3 cp --quiet $J/$n/status/STATE - 2>/dev/null)" ] && { echo "$n exists"; return; }; while true; do for g in "${GP[@]}"; do r=$(bash scripts/runpod/b0_submit.sh $n $s "$g" 18000 150 "$@" 2>&1); echo "$r" | grep -q '"id"' && { echo "$n -> $g $(date -u +%T)"; return; }; done; sleep 120; done; }
for i in 0 1 2 3 4 5; do go avg_dex_$i scripts/pair/jobs/eval_pair.sh $M ROW=m3avg PREP=s3://xray-hands/work/bench/lcd_v1/prep_as_val KEYS=s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/keys.txt "EVAL_ARGS=--shard $i/6 --save-every 1 --no-pen --first-k 4 --rho-avg"; done
for d in oakink ho3d hoi4d arctic; do for i in 0 1 2; do go m3avg_${d}_$i scripts/m3/jobs/eval_m3val.sh $M ROW=m3v2 EVAL_KEYS=s3://xray-hands/work/m3/eval_m3val_v2 SETS=$d "EVAL_ARGS=--shard $i/3 --save-every 1 --no-pen --first-k 4 --rho-avg"; done; done
echo LAUNCHED
