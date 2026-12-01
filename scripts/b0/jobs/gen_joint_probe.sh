# Joint probe on C1-generated hand latents (scripts/b0/gen_joint_probe.py). Env: LORA_SS, LORA_512, PROBE (S3 URIs), ARGS.
set -ex
T=s3://xray-hands/train/b0_dexycb_s0_v1
mkdir -p /workspace/ch /workspace/b0 /workspace/lora
aws s3 cp --quiet $T/encoded_crop_hand/val.tar - | tar -xf - -C /workspace/ch
aws s3 cp --quiet $T/encoded/val.tar - | tar -xf - -C /workspace/b0 --wildcards '*_1024_view/*'
aws s3 cp --quiet s3://xray-hands/masks/amodal_v1/dexycb/index.parquet /workspace/amodal_index.parquet
aws s3 cp --quiet $LORA_SS /workspace/lora/ss.pt; aws s3 cp --quiet $LORA_512 /workspace/lora/512.pt; aws s3 cp --quiet $PROBE /workspace/lora/probe.pt
cd $PX
python3 /root/code/scripts/b0/gen_joint_probe.py --val-hand /workspace/ch/val --val-b0 /workspace/b0/val \
  --amodal-index /workspace/amodal_index.parquet --lora-ss /workspace/lora/ss.pt --lora-512 /workspace/lora/512.pt \
  --probe /workspace/lora/probe.pt --mano /workspace/data/mano/mano_v1_2/models --out $OUT/gen_joint_probe ${ARGS:-}
