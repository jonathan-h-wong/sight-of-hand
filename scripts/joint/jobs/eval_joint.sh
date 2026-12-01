# Joint-flow eval (scripts/joint/eval_joint.py) on a Pixal3D GPU pod. Env: ROW, LORA_SS, LORA_512, JOINT (S3 URIs;
# JOINT empty = rung a), EVAL_ARGS (e.g. --shard i/3, --no-exchange).
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}; E=${ENC:-s3://xray-hands/train/b0_dexycb_s0_v1/encoded_box_obj}
mkdir -p $W/jh $W/co $W/hamer $W/lora
for t in $(aws s3 ls $P/ | awk '/hand_val_.*\.tar/{print $4}'); do aws s3 cp --quiet $P/$t - | tar -xf - -C $W/jh; done
aws s3 cp --quiet $E/val.tar - | tar -xf - -C $W/co --wildcards '*_1024_view/*' || echo "no object val encoding (no ss IoU)"
for f in state_stats.json meta_val.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
aws s3 cp --quiet s3://xray-hands/work/joint/eval_keys.txt $W/eval_keys.txt
REV=aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a
curl -sfL -o $W/hamer/hamer.ckpt https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
curl -sfL -o $W/hamer/mano_mean_params.npz https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/data/mano_mean_params.npz
aws s3 cp --quiet $LORA_SS $W/lora/ss.pt; aws s3 cp --quiet $LORA_512 $W/lora/512.pt
JA=""; [ -n "${JOINT:-}" ] && aws s3 cp --quiet $JOINT $W/lora/joint.pt && JA="--joint $W/lora/joint.pt"
cd $PX
python3 /root/code/scripts/joint/eval_joint.py --hand-dir $W/jh --meta $W/meta_val.parquet --obj-geo $W/obj_geo_val.parquet \
  --keys $W/eval_keys.txt --val-obj $W/co/val --hamer $W/hamer --mano /workspace/data/mano/mano_v1_2/models \
  --stats $W/state_stats.json --lora-ss $W/lora/ss.pt --lora-512 $W/lora/512.pt $JA --row ${ROW:-joint} \
  --out $OUT/eval_${ROW:-joint} ${EVAL_ARGS:-}
