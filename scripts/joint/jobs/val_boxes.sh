# Deployed boxes for the joint-flow eval frames (light GPU pod, scripts/runpod/light_gpu_bootstrap.sh): INSID3 masks
# (box_test.py, 5-shot, 1024 px) on the C1 eval frames (prep_box_test.py --keys), then the prompted amodal head v2
# (train_prompted.py --eval-only) on them -> eval_rows.parquet with the amodal boxes at probability 0.5 and 0.3 (box_t03).
set -ex
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q einops scikit-learn pycocotools torchmetrics termcolor matplotlib pandas pyarrow scipy transformers==4.57.3 \
  opencv-python-headless pillow boto3
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe  # pinned
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751  # pinned
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
mkdir -p $W/data && aws s3 cp --quiet s3://xray-hands/work/joint/val_boxes/data.tar - | tar -xf - -C $W/data
python3 scripts/insid3/box_test.py --data $W/data --insid3 $W/insid3 --dinov3 $W/dinov3 --weights $WF --shots 5 \
  --image-size 1024 --n-vis 0 --out $OUT/insid3 2> >(grep -v '%' >&2)
aws s3 cp --quiet ${CKPT:-s3://xray-hands/work/b0/jobs/prompted_amodal_v2/out/run/ckpt.pt} $W/ckpt.pt
python3 scripts/insid3/train_prompted.py --val-data $W/data --insid3-masks $OUT/insid3/masks --shots 5 --out $OUT/v2 \
  --eval-only $W/ckpt.pt
python3 -c "import pandas as pd; d=pd.read_parquet('$OUT/v2/eval_rows.parquet'); d=d[d.prompt=='insid3']; print(d.groupby('part')[['iou','iou_t03','empty_t03']].mean())"
