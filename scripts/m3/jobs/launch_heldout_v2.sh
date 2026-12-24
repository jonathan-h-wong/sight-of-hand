#!/usr/bin/env bash
# M3 held-out benchmark v2: every usable val contact frame of HO3D (303) and HOI4D (230), 300 of ARCTIC (21 seqs),
# keys s3://xray-hands/work/m3/eval_m3val_v2, GT s3://xray-hands/eval/m3_heldout_v2/<ds>/gt.npz.
# Ours = the single M3 model everywhere: m3r_pair + M3 stage 2 + v2b registration head, learned depth, exchange on
# (as bench_m3v2_learned on DexYCB). Boxes GT + jitter, GT modal matte. HORT: GT boxes, its own WiLoR hand.
set -e
J=s3://xray-hands/work/b0/jobs
EV="PAIR=$J/m3r_pair/out/pair/ckpts/denoiser_ema0.999_step0030000.pt LORA_512_HAND=$J/m3r_hand_512/out/shape512_hand/lora_final_ema0.999.pt LORA_512_OBJ=$J/m3r_obj_512/out/shape512_obj/lora_final_ema0.999.pt RHO_HEAD=$J/rho_m3_v2b/out/rho/rho_head.pt EVAL_KEYS=s3://xray-hands/work/m3/eval_m3val_v2 OBJ_DEPTHS=learned ROW=m3v2"
for spec in ho3d:3 hoi4d:2 arctic:3; do
  ds=${spec%:*}; n=${spec#*:}
  for i in $(seq 0 $((n - 1))); do
    bash scripts/runpod/b0_submit.sh m3hb2_${ds}_$i scripts/m3/jobs/eval_m3val.sh "${GPU:-NVIDIA H100 80GB HBM3}" 10800 150 \
      $EV SETS=$ds "EVAL_ARGS=--shard $i/$n --save-every 1 --no-pen"
  done
  BOOT=scripts/runpod/light_gpu_bootstrap.sh \
    bash scripts/runpod/b0_submit.sh m3hb2_hort_$ds ../sight-of-hand-eval/scripts/bench/jobs/hort.sh "${HORT_GPU:-NVIDIA L40S}" 7200 100 \
    EVAL_CODE=s3://xray-hands/work/bench/code_eval_m3v2.tgz GT=s3://xray-hands/eval/m3_heldout_v2/$ds/gt.npz MCCHO_ROWS=skip
done
