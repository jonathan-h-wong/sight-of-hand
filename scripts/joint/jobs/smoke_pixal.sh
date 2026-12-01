# Joint-flow smoke test on a Pixal3D pod: box-crop object encode of the prep smoke samples (train + val), 30 joint
# training steps per batch split, a joint checkpoint, and eval_joint on 3 frames (rung a with C1's LoRAs, then the
# checkpoint as rung d). Inputs: the prep smoke job's outputs (PREP).
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_smoke}; C1=s3://xray-hands/work/b0/jobs
cd $PX
mkdir -p $W/jh_train $W/jh_val $W/hamer $W/lora
for f in obj_geo_train.parquet obj_geo_val.parquet state_stats.json meta_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
for sp in train val; do for t in $(aws s3 ls $P/ | awk "/hand_${sp}_.*\.tar/{print \$4}"); do aws s3 cp --quiet $P/$t - | tar -xf - -C $W/jh_$sp; done; done
SM=s3://xray-hands/work/joint/smoke_enc.tar
if aws s3 ls $SM > /dev/null 2>&1; then mkdir -p $W/b0 && aws s3 cp --quiet $SM - | tar -xf - -C $W/b0; else
ex=""; for sp in train val; do
  [ $sp = train ] && ex="--res 512 --ss-from-dg" || ex="--roundtrip 8 --overlays 4"
  python3 /root/code/scripts/b0/encode_b0.py --split $sp --out $W/b0 --data /workspace/data --workers 8 --crop obj \
    --crop-pad 1.5 --crop-geo $W/obj_geo_$sp.parquet $ex
  cp $W/b0/$sp/encode_summary.json $OUT/encode_summary_$sp.json
done
tar -cf - -C $W/b0 . | aws s3 cp --quiet - $SM; fi
cp $W/b0/val/p1_roundtrip.json $OUT/ 2>/dev/null || true; cp -r $W/b0/val/p2 $OUT/p2 2>/dev/null || true
REV=aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a
curl -sfL -o $W/hamer/hamer.ckpt https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
curl -sfL -o $W/hamer/mano_mean_params.npz https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/data/mano_mean_params.npz
aws s3 cp --quiet $C1/train_c1_obj_ss64/out/ss64/lora_final_ema0.999.pt $W/lora/ss.pt
aws s3 cp --quiet $C1/train_c1_obj_shape512/out/shape512/lora_final_ema0.999.pt $W/lora/512.pt
A="--data $W/b0 --hand-dir $W/jh_train --stats $W/state_stats.json --hamer $W/hamer --mano /workspace/data/mano/mano_v1_2/models --init-obj-lora $W/lora/ss.pt"
for s in 2 4; do
  python3 /root/code/scripts/joint/train_joint.py $A --out $W/j$s --steps 30 --log-every 2 --save-every 30 --batch-split $s \
    --workers 4 2>&1 | grep -v "it/s\]" | tail -40
done
[ -n "${TRAIN_ONLY:-}" ] && exit 0
ls -la $W/j2
cp $W/j2/joint_final_ema0.999.pt $OUT/ 2>/dev/null || true
ls $W/jh_val | head -3 | sed 's/.npz//' > $W/keys3.txt
E="--hand-dir $W/jh_val --meta $W/meta_val.parquet --obj-geo $W/obj_geo_val.parquet --keys $W/keys3.txt --val-obj $W/b0/val --hamer $W/hamer --mano /workspace/data/mano/mano_v1_2/models --stats $W/state_stats.json --lora-ss $W/lora/ss.pt --lora-512 $W/lora/512.pt --save-every 1"
python3 /root/code/scripts/joint/eval_joint.py $E --row a --out $OUT/eval_a
python3 /root/code/scripts/joint/eval_joint.py $E --row d --joint $W/j2/joint_final_ema0.999.pt --out $OUT/eval_d
