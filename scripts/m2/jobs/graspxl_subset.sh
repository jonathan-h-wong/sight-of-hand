# GraspXL MANO subset for M2 (scripts/m2/graspxl_subset.py) on a CPU pod. Env: DEST (S3 prefix), TRAIN_PERMIL, WORKERS.
set -ex
python3 scripts/m2/graspxl_subset.py --out ${DEST:-s3://xray-hands/train/m2_graspxl_v1} \
  --train-permil ${TRAIN_PERMIL:-100} --workers ${WORKERS:-48}
