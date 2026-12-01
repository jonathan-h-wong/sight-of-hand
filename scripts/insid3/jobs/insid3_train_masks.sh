# INSID3 masks for one part of the prompted head's training frames (scripts/insid3/insid3_train_masks.py) on a light
# GPU pod. Env: PART, NPARTS (frame shards round-robin), SHOTS (5). Uploads the part's frames, GT masks and INSID3
# masks as s3://xray-hands/work/insid3/prompted_train_v1/part_$PART.tar (with index_part$PART.parquet).
set -ex
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q einops scikit-learn pycocotools torchmetrics termcolor matplotlib pandas pyarrow scipy boto3
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
mkdir -p $W/data && aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $W/data
python3 scripts/insid3/prep_prompted_train.py --out $W/pa --shard $PART/$NPARTS --workers $(nproc)
python3 scripts/insid3/insid3_train_masks.py --frames $W/pa --refs $W/data --insid3 $W/insid3 --dinov3 $W/dinov3 \
  --weights $WF --shots ${SHOTS:-5} 2> >(grep -v '%' >&2)
mv $W/pa/index.parquet $W/pa/index_part$PART.parquet
tar -cf $W/part_$PART.tar -C $W/pa . && aws s3 cp --quiet $W/part_$PART.tar s3://xray-hands/work/insid3/prompted_train_v1/part_$PART.tar
echo "uploaded part $PART: $(ls $W/pa/*_ins.png | wc -l) INSID3 masks"
