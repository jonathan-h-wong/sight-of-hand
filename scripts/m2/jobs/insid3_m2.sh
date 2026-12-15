# M2 prompted-head frames + their INSID3 masks, one part, on a light GPU pod (scripts/runpod/light_gpu_bootstrap.sh).
# scripts/m2/prep_prompted_m2.py (renders composited over HDRI crops, 4:3 window; each object's own frame-0 views as
# INSID3 references) -> scripts/insid3/insid3_train_masks.py (INSID3 as M1's box test: pinned repo, DINOv3 ViT-L at
# 1024 px, 5 shots per class; classes 'hand' and the frame's object). Uploads $DST/<split>_part_$PART.tar.
# Env: DROP_OCC (1: no occluder-augmented frames), SPLIT (train | val), PART, NPARTS, MAX_FRAMES (30000), DST, SRC, NHDRI (200), AS_IS (1: scene renders, frames
# used as they are, no HDRI composite).
set -ex
W=/workspace; SRC=${SRC:-s3://xray-hands/train/m2_forehoi_v1}; DST=${DST:-s3://xray-hands/work/m2/prompted_v1}
SP=${SPLIT:-train}; P=${PART:-0}; N=${NPARTS:-1}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q einops scikit-learn pycocotools torchmetrics termcolor matplotlib pandas pyarrow scipy boto3 opencv-python-headless pillow
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
if [ -z "${AS_IS:-}" ]; then
  mkdir -p $W/hdri && aws s3 ls s3://xray-hands/raw/polyhaven/hdri_2k/ | awk '{print $4}' | grep '\.hdr$' | \
    awk 'NR % 5 == 0' | head -${NHDRI:-200} | xargs -P 16 -I{} aws s3 cp --quiet s3://xray-hands/raw/polyhaven/hdri_2k/{} $W/hdri/{}
fi
python3 scripts/m2/prep_prompted_m2.py --src $SRC --split $SP --max-frames ${MAX_FRAMES:-30000} $([ -n "${AS_IS:-}" ] && echo --as-is || echo --hdri $W/hdri) \
  --out $W/pa --refs-out $W/pa_refs --part $P/$N --workers $(nproc) ${DROP_OCC:+--drop-occluder}
python3 scripts/insid3/insid3_train_masks.py --frames $W/pa --refs $W/pa_refs --insid3 $W/insid3 --dinov3 $W/dinov3 \
  --weights $WF --shots ${SHOTS:-5} --check 4 2> >(grep -v '%' >&2)
cp $W/pa_refs/refs.parquet $W/pa/refs_part$P.parquet
tar -cf $W/${SP}_part_$P.tar -C $W/pa . && aws s3 cp --quiet $W/${SP}_part_$P.tar $DST/${SP}_part_$P.tar
tar -cf $W/${SP}_refs_$P.tar -C $W/pa_refs . && aws s3 cp --quiet $W/${SP}_refs_$P.tar $DST/${SP}_refs_$P.tar
echo "uploaded $SP part $P: $(ls $W/pa/*_ins.png | wc -l) INSID3 masks"
