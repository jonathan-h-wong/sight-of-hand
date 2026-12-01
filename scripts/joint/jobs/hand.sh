# Phase 0: the HaMeR flow head alone (scripts/joint/train_hand.py), light GPU pod. Inputs from the prep job (DST).
# Env: STEPS (20000), BATCH (64), RUN_NAME (hand_phase0), ARGS.
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q timm==1.0.15 einops trimesh rtree scipy pandas pyarrow boto3 wandb
mkdir -p $W/data/mano $W/jh_train $W/jh_val $W/hamer
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $W/data/mano/ && (cd $W/data/mano && python3 -m zipfile -e mano_v1_2.zip .)
for t in $(aws s3 ls $P/ | awk '/hand_train_.*\.tar/{print $4}'); do aws s3 cp --quiet $P/$t - | tar -xf - -C $W/jh_train; done
for t in $(aws s3 ls $P/ | awk '/hand_val_.*\.tar/{print $4}'); do aws s3 cp --quiet $P/$t - | tar -xf - -C $W/jh_val; done
for f in state_stats.json meta_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
aws s3 cp --quiet s3://xray-hands/work/joint/eval_keys.txt $W/eval_keys.txt
REV=aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a
curl -sfL -o $W/hamer/hamer.ckpt https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
curl -sfL -o $W/hamer/mano_mean_params.npz https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/data/mano_mean_params.npz
ls $W/jh_train | wc -l; ls $W/jh_val | wc -l
python3 scripts/joint/train_hand.py --train $W/jh_train --val $W/jh_val --eval-keys $W/eval_keys.txt --stats $W/state_stats.json \
  --hamer $W/hamer --mano $W/data/mano/mano_v1_2/models --out $OUT/hand --steps ${STEPS:-20000} --batch ${BATCH:-64} \
  --wandb --run-name ${RUN_NAME:-hand_phase0} ${ARGS:-}
(cd $OUT/hand && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
