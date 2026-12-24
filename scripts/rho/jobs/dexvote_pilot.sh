# Vote-retrain pilot on DexYCB: fine-tune the v5s head on generated train pairs given as MODE=vote (50% voxel vote of
# 4 seeds, re-encoded) or MODE=single (seed 0 only), same 2,000 pairs; validate / select on the 300 DexYCB contact val
# frames in the same form; then score the result on both val inputs (single and vote).
# Env: MODE (vote|single), SEEDS_S3 (space-separated sample_latents outputs, seed 0 first, each <prefix>/train/<key>.npz),
#   VAL_VOTE (S3 prefix of val/<key>.npz votes), VAL_SINGLE (S3 prefix of val/<key>.npz single samples), VAL_KEYS (S3
#   key list), INIT_CKPT, ARCH (v5 default, or v2: the head INIT_CKPT is), STEPS (default 6000).
set -ex -o pipefail
W=/workspace; T=s3://xray-hands/train
export SOURCES="${SOURCES:-dexycb|$T/b0_dexycb_s0_v1/encoded_box_hand_p15|$T/b0_dexycb_s0_v1/encoded_box_obj}"
EVAL_ONLY=1 EVAL_CKPTS= bash scripts/rho/jobs/train_rho.sh  # deps + encodings to $W/dexycb/{h,o}
aws s3 cp --quiet $INIT_CKPT $W/init.pt
aws s3 cp --quiet $VAL_KEYS $W/val_keys.txt
curl -sL -o $W/ss_dec.safetensors https://huggingface.co/microsoft/TRELLIS-image-large/resolve/main/ckpts/ss_dec_conv3d_16l8_fp16.safetensors
i=0; L=""
for p in $SEEDS_S3; do d=$W/seeds/seed$i; mkdir -p $d; aws s3 sync --quiet $p/train $d/train; L=$L${L:+,}$d; i=$((i + 1)); done
S=$W/samp/dexycb; mkdir -p $S/train $S/val $W/valv $W/vals
aws s3 sync --quiet $VAL_VOTE $W/valv; aws s3 sync --quiet $VAL_SINGLE $W/vals
for k in $(cat $W/val_keys.txt); do [ -f $W/vals/val/$k.npz ] && [ -f $W/valv/val/$k.npz ] || sed -i "/^$k\$/d" $W/val_keys.txt; done
if [ "$MODE" = vote ]; then
  python3 scripts/rho/build_population.py --name dexycb --split train --gt-hand $W/dexycb/h --gt-obj $W/dexycb/o \
    --seeds $L --decoder $W/ss_dec.safetensors --encoder $W/ss_enc.safetensors --out $W/pop --thresholds 0.5 --no-pairs
  cp $W/pop/dexycb_vote_t50/train/*.npz $S/train/
  for k in $(cat $W/val_keys.txt); do cp $W/valv/val/$k.npz $S/val/; done
else
  cp $W/seeds/seed0/train/*.npz $S/train/
  for k in $(cat $W/val_keys.txt); do cp $W/vals/val/$k.npz $S/val/; done
fi
ls $S/train | wc -l; ls $S/val | wc -l
aws s3 sync --quiet s3://xray-hands/work/b0/rho_points_v1 $W/pts_cache || true
rm -f $W/pts_cache/dexycb_s_*.pt  # the sampled split's points are this run's own (vote vs single)
G=(--hand-root $W/dexycb/h --obj-root $W/dexycb/o --hand-geo "$W/dexycb/h_geo/*.parquet" --obj-geo "$W/dexycb/o_geo/*.parquet" --names dexycb)
if [ "${ARCH:-v5}" = v5 ]; then AA="--arch v5 --fine-sel 256 --loops-min 2 --loops-max 2 --loops-eval 2 --points-cache $W/pts_cache"
else AA="--arch $ARCH"; fi
python3 scripts/rho/train_rho.py "${G[@]}" --sampled $S --out $OUT/rho $AA --steps ${STEPS:-6000} \
  --batch 32 --lr 5e-5 --warmup 0 --val-every 1000 --sampled-weight 3 --select dexycb_s --init-from $W/init.pt
for v in single vote; do  # the fine-tuned head (and the init, as the reference) on both val inputs
  E=$W/eval_$v/dexycb; mkdir -p $E/val
  for k in $(cat $W/val_keys.txt); do cp $W/val$([ $v = vote ] && echo v || echo s)/val/$k.npz $E/val/; done
  rm -f $W/pts_cache/dexycb_s_val.pt
  python3 scripts/rho/train_rho.py "${G[@]}" --sampled $E --eval-only $OUT/rho/rho_head.pt --out $OUT/eval_${v} --points-cache $W/pts_cache --loops-eval 2
  rm -f $W/pts_cache/dexycb_s_val.pt
  python3 scripts/rho/train_rho.py "${G[@]}" --sampled $E --eval-only $W/init.pt --out $OUT/eval_init_${v} --points-cache $W/pts_cache --loops-eval 2
done
