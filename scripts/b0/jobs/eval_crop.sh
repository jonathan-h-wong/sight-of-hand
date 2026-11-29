# C1 evaluation (scripts/b0/eval_crop.py). Env: ROW, LORA_{SS,512}_{HAND,OBJ} (S3 URIs), MODES, EVAL_ARGS.
set -ex
T=s3://xray-hands/train/b0_dexycb_s0_v1
for p in b0:encoded ch:encoded_crop_hand co:encoded_crop_obj; do
  d=/workspace/${p%%:*}; mkdir -p $d; aws s3 cp --quiet $T/${p#*:}/val.tar - | tar -xf - -C $d
done
aws s3 cp --quiet s3://xray-hands/masks/amodal_v1/dexycb/index.parquet /workspace/amodal_index.parquet
if [ -n "${AMODAL:-}" ]; then  # amodal mask maps over the crop encodings (renders_cond/<key>/view00_mask{,_gt}.png)
  M=$T/amodal_masks_v1
  aws s3 cp --quiet $M/hand_val.tar - | tar -xf - -C /workspace/ch
  aws s3 cp --quiet $M/obj_val.tar - | tar -xf - -C /workspace/co
fi
mkdir -p /workspace/lora
LA=""
for v in SS_HAND 512_HAND SS_OBJ 512_OBJ; do
  n=LORA_$v; [ -n "${!n:-}" ] || continue
  aws s3 cp --quiet ${!n} /workspace/lora/$v.pt
  f=$(echo $v | tr A-Z a-z); LA="$LA --lora-${f%%_*}-${f#*_} /workspace/lora/$v.pt"
done
cd $PX
python3 /root/code/scripts/b0/eval_crop.py --val-hand /workspace/ch/val --val-obj /workspace/co/val --val-b0 /workspace/b0/val \
  --amodal-index /workspace/amodal_index.parquet --out $OUT/eval_${ROW:-c1} --row ${ROW:-c1} --modes ${MODES:-ss,gt512,cascade512} \
  $LA ${EVAL_ARGS:-}
