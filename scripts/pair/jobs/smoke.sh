# Paired Pixal3D smoke test on one H100: (1) eval_pair.py on 3 eval frames, pair at init (C1 hand + C1-box object
# slots); (2) train_pair.py for 30 steps on val encodings standing in for train (C1 hand oracle crops + box-crop object),
# TRAIN_ONLY=1 skips both evals (no H100 needed). With the grad check, held-out check and a resume from step 20. Checks plumbing only, not results.
set -ex
W=/workspace; P=s3://xray-hands/work/joint/prep_v1; T=s3://xray-hands/train/b0_dexycb_s0_v1; J=s3://xray-hands/work/b0/jobs
mkdir -p $W/ch $W/co $W/lora $W/geo
for f in meta_val.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
aws s3 cp --quiet s3://xray-hands/work/joint/eval_keys.txt - | head -3 > $W/keys3.txt
aws s3 cp --quiet $J/train_c1_hand_ss64/out/ss64/lora_final_ema0.999.pt $W/lora/hss.pt
aws s3 cp --quiet $J/train_c1_hand_shape512/out/shape512/lora_final_ema0.999.pt $W/lora/h512.pt
aws s3 cp --quiet $J/c1box_ss64/out/ss64/lora_final_ema0.999.pt $W/lora/oss.pt
aws s3 cp --quiet $J/c1box_512/out/shape512/lora_final_ema0.999.pt $W/lora/o512.pt
cd $PX
[ -n "${TRAIN_ONLY:-}" ] || python3 /root/code/scripts/pair/eval_pair.py --meta $W/meta_val.parquet --obj-geo $W/obj_geo_val.parquet \
  --keys $W/keys3.txt --lora-ss-hand $W/lora/hss.pt --lora-ss-obj $W/lora/oss.pt --lora-512-hand $W/lora/h512.pt \
  --lora-512-obj $W/lora/o512.pt --row smoke --out $OUT/eval_smoke
aws s3 cp --quiet $T/encoded_crop_hand/val.tar - | tar -xf - -C $W/ch
aws s3 cp --quiet $T/encoded_box_obj/val.tar - | tar -xf - -C $W/co
aws s3 cp --quiet $T/encoded_crop_hand/crop_geo_val.parquet $W/geo/hand_geo_val.parquet
for d in ch co; do ln -sfn $W/$d/val $W/$d/train; done
A="--hand-data $W/ch --obj-data $W/co --hand-geo $W/geo/hand_geo_val.parquet --obj-geo $W/obj_geo_val.parquet \
  --meta $W/meta_val.parquet --val-hand-data $W/ch --val-obj-data $W/co --init-hand-lora $W/lora/hss.pt \
  --init-obj-lora $W/lora/oss.pt --batch 4 --batch-split 2 --workers 8 --log-every 2 --save-every 20 --val-every 10"
python3 /root/code/scripts/pair/train_pair.py $A --out $OUT/pair_smoke --steps 20
python3 /root/code/scripts/pair/train_pair.py $A --out $OUT/pair_smoke --steps 30 --resume
ls -la $OUT/pair_smoke $OUT/pair_smoke/ckpts
python3 - $OUT/pair_smoke/pair_final_ema0.999.pt <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu")
up = [k for k in sd if k.endswith("up.weight")]
print(len(sd), "tensors;", "exchange up-proj norms:", [round(float(sd[k].norm()), 5) for k in up[:4]])
PY
[ -n "${TRAIN_ONLY:-}" ] || python3 /root/code/scripts/pair/eval_pair.py --meta $W/meta_val.parquet --obj-geo $W/obj_geo_val.parquet \
  --keys $W/keys3.txt --pair $OUT/pair_smoke/pair_final_ema0.999.pt --lora-512-hand $W/lora/h512.pt \
  --lora-512-obj $W/lora/o512.pt --row smoke_trained --out $OUT/eval_smoke_trained
