# DexYCB common benchmark split (sight-of-hand-eval scripts/bench/lcd_split.py): deployed boxes + crop prep for the
# test frames, so eval_pair.py runs on them exactly as on val. Light GPU pod (scripts/runpod/light_gpu_bootstrap.sh).
#   1. INSID3 (5-shot, train references) + prompted amodal head v2 on the split's frames -> v2/eval_rows.parquet
#      (data: prep_box_test.py --query-split test --keys keys.txt, tarred to $BOXDATA)
#   2. prep_joint.py --split test --keys keys.txt with those boxes -> meta_test.parquet, obj_geo_test.parquet, hand npz
# Env: BOXDATA (S3 tar of the prep_box_test output), KEYS (S3 keys.txt), DST (S3 prefix), PADS (hand pad, 1.5).
set -ex
W=/workspace; D=$W/data
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q einops scikit-learn pycocotools torchmetrics termcolor matplotlib pandas pyarrow scipy transformers==4.57.3 \
  opencv-python-headless pillow boto3 timm==1.0.15 trimesh rtree pyyaml
aws s3 cp --quiet $KEYS $W/keys.txt
# 1. boxes
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
aws s3 cp --quiet s3://xray-hands/work/cache/$(basename $WF) $WF || curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
mkdir -p $W/bd && aws s3 cp --quiet $BOXDATA - | tar -xf - -C $W/bd
python3 scripts/insid3/box_test.py --data $W/bd --insid3 $W/insid3 --dinov3 $W/dinov3 --weights $WF --shots 5 \
  --image-size 1024 --n-vis 0 --out $OUT/insid3 2> >(grep -v '%' >&2)
aws s3 cp --quiet s3://xray-hands/work/b0/jobs/prompted_amodal_v2/out/run/ckpt.pt $W/ckpt.pt
python3 scripts/insid3/train_prompted.py --val-data $W/bd --insid3-masks $OUT/insid3/masks --shots 5 --out $OUT/v2 \
  --eval-only $W/ckpt.pt
python3 -c "import pandas as pd; d=pd.read_parquet('$OUT/v2/eval_rows.parquet'); d=d[d.prompt=='insid3']; print(d.groupby('part')[['iou','iou_t03','empty_t03']].mean())"
# 2. prep
mkdir -p $D/mano $D/dexycb
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $D/mano/ && (cd $D/mano && python3 -m zipfile -e mano_v1_2.zip .)
aws s3 cp --quiet s3://xray-hands/raw/dexycb/models.tar.gz - | tar -xzf - -C $D/dexycb --wildcards '*textured_simple.obj'
aws s3 cp --quiet s3://xray-hands/raw/dexycb/calibration.tar.gz - | tar -xzf - -C $D/dexycb
SUBJ=$(cut -d_ -f1 $W/keys.txt | sort -u | sed 's/^\(.*\)$/\1.tar.gz/')
echo "$SUBJ" | xargs -P 10 -I{} sh -c "aws s3 cp --quiet s3://xray-hands/raw/dexycb/{} - | tar -xzf - -C $D/dexycb --wildcards --no-anchored 'labels_*.npz' meta.yml && echo labels {}"
HM=$W/hamer; mkdir -p $HM; REV=aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a
curl -sfL -o $HM/hamer.ckpt https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
curl -sfL -o $HM/mano_mean_params.npz https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/data/mano_mean_params.npz
aws s3 cp --quiet s3://xray-hands/work/joint/jitter.json $W/jitter.json
python3 scripts/joint/prep_joint.py --split test --keys $W/keys.txt --data $D --hamer $HM --jitter $W/jitter.json \
  --val-boxes $OUT/v2/eval_rows.parquet --pads ${PADS:-1.5} --out $W/jp --workers $(( $(nproc) - 4 ))
tar -cf - -C $W/jp hand_test | aws s3 cp --quiet - $DST/hand_test_0.tar
for f in meta_test.parquet obj_geo_test.parquet pads_test.json summary_test.json; do
  [ -f $W/jp/$f ] && aws s3 cp --quiet $W/jp/$f $DST/$f && cp $W/jp/$f $OUT/ || true
done
python3 -c "import pandas as pd; m=pd.read_parquet('$W/jp/meta_test.parquet'); print(len(m)); print(m.box_src_hand.value_counts(), m.box_src_obj.value_counts())"
