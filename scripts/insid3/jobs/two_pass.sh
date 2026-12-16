# Two-pass INSID3 on the DexYCB box-test val frames (scripts/insid3/two_pass.py) on a light GPU pod, then the
# prompted amodal heads scored with each variant's pass-2 masks as prompts (eval only: no training on DexYCB).
# Env: REUSE (s3 out dir of an earlier run: masks only, then the head eval), VARIANTS (two_pass.py --variants), HEADS (name=s3 ckpt,...), LIMIT.
set -ex
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q einops scikit-learn pycocotools torchmetrics termcolor matplotlib pandas pyarrow scipy transformers==4.57.3 opencv-python-headless
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe  # pinned
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751  # pinned
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
mkdir -p $W/data && aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $W/data
aws s3 sync --quiet s3://xray-hands/work/b0/jobs/insid3_box_v1/out/s1024/masks $W/insid3_masks
V=${VARIANTS:-p15_full=1.5:full,p15_crop=1.5:crop,p25_crop=2.5:crop}
if [ -n "${REUSE:-}" ]; then  # REUSE=<s3 out of an earlier run>: skip INSID3, take its masks; missing ones = pass 1
  aws s3 sync --quiet $REUSE $OUT --exclude 'heads/*'
  for v in ${V//,/ }; do n=${v%%=*}; for f in $W/insid3_masks/*_k5.png; do [ -f $OUT/$n/masks/$(basename $f) ] || cp $f $OUT/$n/masks/; done; done
else
python3 scripts/insid3/two_pass.py --data $W/data --pass1 $W/insid3_masks --insid3 $W/insid3 --dinov3 $W/dinov3 \
  --weights $WF --variants $V ${LIMIT:+--limit $LIMIT} --out $OUT 2> >(grep -v '%' >&2)
fi
HEADS=${HEADS:-real=s3://xray-hands/work/b0/jobs/prompted_amodal_v2/out/run/ckpt.pt,ig2=s3://xray-hands/work/b0/jobs/m2ig2_prompted/out/run/ckpt.pt}
mkdir -p $W/ck; E=""; for x in ${HEADS//,/ }; do aws s3 cp --quiet ${x#*=} $W/ck/${x%%=*}.pt; E="$E,${x%%=*}=$W/ck/${x%%=*}.pt"; done
VS=""; for v in ${V//,/ }; do VS="$VS,${v%%=*}=$W/data:$OUT/${v%%=*}/masks"; done
python3 scripts/insid3/train_prompted.py --eval-only ${E#,} --val-data $W/data --insid3-masks $W/insid3_masks \
  --val-sets ${VS#,} ${LIMIT:+--val-limit $LIMIT} --out $OUT/heads
