# Noisy-depth fine-tune smoke test on one GPU: train_pair.py --init-pair pair_s0 --rho-jitter for 20 steps on the DexYCB
# val encodings standing in for train. Checks the decoded occupancy, the re-encode match and the jittered step; not results.
set -ex
W=/workspace; P=s3://xray-hands/work/joint/prep_v1; T=s3://xray-hands/train/b0_dexycb_s0_v1; J=s3://xray-hands/work/b0/jobs
mkdir -p $W/ch $W/co $W/geo
for f in meta_val.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
aws s3 cp --quiet $J/pair_s0/out/pair/pair_final_ema0.999.pt $W/init_pair.pt
aws s3 cp --quiet $T/encoded_box_hand_p15/val.tar - | tar -xf - -C $W/ch
aws s3 cp --quiet $T/encoded_box_obj/val.tar - | tar -xf - -C $W/co
aws s3 cp --quiet $T/encoded_box_hand_p15/crop_geo_val.parquet $W/geo/hand_geo_val.parquet
for d in ch co; do ln -sfn $W/$d/val $W/$d/train; done
cd $PX
python3 /root/code/scripts/pair/train_pair.py --hand-data $W/ch --obj-data $W/co --hand-geo $W/geo/hand_geo_val.parquet \
  --obj-geo $W/obj_geo_val.parquet --meta $W/meta_val.parquet --init-pair $W/init_pair.pt --rho-jitter 0.021 \
  --batch 8 --batch-split 4 --workers 8 --log-every 2 --save-every 1000 --val-every 0 --steps 20 --lr-adapter 1e-4 \
  --lr-new 1e-4 --out $OUT/pair_jitter_smoke
