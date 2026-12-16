# INSID3 per-frame cost by stage, stock vs streaming-style path, with mask parity (scripts/insid3/profile_insid3.py),
# on a light GPU pod (scripts/runpod/b0_submit.sh with BOOT=scripts/runpod/light_gpu_bootstrap.sh).
# Env: SIZES (512,1024), SHOTS (1,5), N (60 frames), DATA (S3 tar from prep_box_test.py).
set -ex
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q einops scikit-learn pycocotools torchmetrics termcolor matplotlib pandas pyarrow scipy
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe  # pinned
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751  # pinned
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth  # official file name; the 8 hex digits are its sha256 prefix
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
mkdir -p $W/data && aws s3 cp --quiet ${DATA:-s3://xray-hands/work/insid3/box_test_v1/data.tar} - | tar -xf - -C $W/data
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
lscpu | grep -E 'Model name|^CPU\(s\)'
python3 scripts/insid3/profile_insid3.py --data $W/data --insid3 $W/insid3 --dinov3 $W/dinov3 --weights $WF \
  --sizes ${SIZES:-512,1024} --shots ${SHOTS:-1,5} --n ${N:-60} --out $OUT 2> >(grep -v '%' >&2)
