# M2 ForeHOI training set (scripts/m2/forehoi_build.py) on a CPU pod (scripts/runpod/cpu_submit.sh). Env: PART (i/n),
# DEST (S3 prefix, default s3://xray-hands/train/m2_forehoi_v1), WORKERS, LIMIT.
set -ex
pip install -q trimesh embreex rtree scipy libigl pillow opencv-python-headless
D=/workspace/data; mkdir -p $D/mano
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $D/mano/ && (cd $D/mano && python3 -m zipfile -e mano_v1_2.zip .)
git clone -q --depth 1 https://github.com/jonathan-h-wong/sight-of-hand-eval /workspace/eval
export PYTHONPATH=$PWD:/workspace/eval
python3 scripts/m2/forehoi_build.py --out ${DEST:-s3://xray-hands/train/m2_forehoi_v1} --part ${PART:-0/1} \
  --workers ${WORKERS:-$(( $(nproc) - 2 ))} --mano-dir $D/mano/mano_v1_2/models ${LIMIT:+--limit $LIMIT}
