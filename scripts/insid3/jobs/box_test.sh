# INSID3 box test on a light GPU pod (scripts/runpod/light_gpu_bootstrap.sh on the default CUDA image; PyTorch
# installed here). Env: SHOTS (default
# 1,5), IMAGE_SIZE (1024), DATA (S3 tar from prep_box_test.py), ARGS (extra box_test.py flags).
set -ex
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q einops scikit-learn pycocotools torchmetrics termcolor matplotlib pandas pyarrow scipy
git clone -q --depth 1 https://github.com/visinf/insid3 $W/insid3
git clone -q --depth 1 https://github.com/facebookresearch/dinov3 $W/dinov3
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth  # official file name; the 8 hex digits are its sha256 prefix
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
mkdir -p $W/data && aws s3 cp --quiet ${DATA:-s3://xray-hands/work/insid3/box_test_v1/data.tar} - | tar -xf - -C $W/data
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python3 scripts/insid3/box_test.py --data $W/data --insid3 $W/insid3 --dinov3 $W/dinov3 --weights $WF \
  --shots ${SHOTS:-1,5} --image-size ${IMAGE_SIZE:-1024} --out $OUT ${ARGS:-} 2> >(grep -v '%' >&2)
