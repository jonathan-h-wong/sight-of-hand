#!/usr/bin/env bash
# Rho head v6 (gap head): same data mix as rho_m3_v5s (4 encoded sources + generated samples x3, decoded-point cache),
# warm start from rho_m3_v5s (v2 backbone + point embedding), 20k steps on one RTX 6000 Ada (~2.5 h).
set -e
T=s3://xray-hands/train; S=s3://xray-hands/work/b0
SRC="dexycb|$T/b0_dexycb_s0_v1/encoded_box_hand_p15|$T/b0_dexycb_s0_v1/encoded_box_obj"
for d in arctic ho3d hoi4d; do SRC="$SRC $d|$T/m3_${d}_v1/encoded_box_hand_p15|$T/m3_${d}_v1/encoded_box_obj_p15"; done
SAMP=""; for d in dexycb arctic ho3d hoi4d; do SAMP="$SAMP $d|$S/rho_sampled/$d"; done
bash scripts/runpod/b0_submit.sh ${JOB:-rho_m3_v6s} scripts/rho/jobs/train_rho.sh "NVIDIA RTX 6000 Ada Generation" 14400 200 \
  "SOURCES=$SRC" "SAMPLED=${SAMP# }" POINTS_S3=$S/rho_points_v1 INIT_CKPT=$S/jobs/rho_m3_v5s/out/rho/rho_head.pt \
  "TRAIN_ARGS=--arch v6 --select dexycb_s,arctic_s,ho3d_s,hoi4d_s --sampled-weight 3 --steps ${STEPS:-20000} --batch 32 --lr 1e-4 --center-gt-p 0.5 --init-from /workspace/init.pt"
