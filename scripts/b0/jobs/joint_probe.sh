# MANO joint probe on clean C1 hand-crop latents (scripts/b0/joint_probe.py). Env: PROBE_ARGS (extra flags).
set -ex
E=s3://xray-hands/train/b0_dexycb_s0_v1/encoded_crop_hand
mkdir -p /workspace/ch
for t in val train_0 train_1; do  # only the 512 shape latents (+ scale json) are needed
  aws s3 cp --quiet $E/$t.tar - | tar -xf - -C /workspace/ch --wildcards '*/shape_latents/shape_enc_next_dc_f16c32_fp16_512_view/*'
done
aws s3 cp --quiet s3://xray-hands/work/vae_probe_v2/ckpt/attn_latent_hard3.pt /workspace/attn_latent_hard3.pt
nproc; nvidia-smi --query-gpu=name,memory.total --format=csv
python3 /root/code/scripts/b0/joint_probe.py --crop-root /workspace/ch --mano /workspace/data/mano/mano_v1_2/models \
  --out $OUT/joint_probe --init /workspace/attn_latent_hard3.pt --workers ${WORKERS:-20} ${PROBE_ARGS:-}
