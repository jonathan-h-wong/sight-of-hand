# Deployed boxes on the M2 synthetic frames (scripts/m2/predict_boxes_m2.py): the M2 prompted head (CKPT) with the
# INSID3 prompts of every prompted frame (SRC: insid3_m2.sh DST), train and val, -> DST (boxes_*, meta_*, stats_*).
# Light GPU pod. Env: SRC, CKPT, DST.
set -ex
W=/workspace
SRC=${SRC:-s3://xray-hands/work/m2/prompted_v2}
CKPT=${CKPT:-s3://xray-hands/work/b0/jobs/m2v2_prompted/out/run/ckpt.pt}
DST=${DST:-s3://xray-hands/work/m2/boxes_v2}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.57.3 opencv-python-headless einops scipy pandas pyarrow pillow boto3
aws s3 cp --quiet $CKPT $W/ckpt.pt
for s in val train; do
  mkdir -p $W/pa/$s
  for t in $(aws s3 ls $SRC/ | awk -v s=$s '$4 ~ "^"s"_part_.*\\.tar$" {print $4}'); do aws s3 cp --quiet $SRC/$t - | tar -xf - -C $W/pa/$s; done
  python3 scripts/m2/predict_boxes_m2.py --frames $W/pa/$s --ckpt $W/ckpt.pt --split $s --out $OUT/boxes
  rm -rf "${W:?}/pa/${s:?}"
done
aws s3 cp --quiet --recursive $OUT/boxes $DST
