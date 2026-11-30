# Prompted full-image amodal head (scripts/insid3/train_prompted.py) on a light GPU pod
# (scripts/runpod/light_gpu_bootstrap.sh; no NATTEN, so any recent GPU). Steps: training frames from S3 -> batch-size
# benchmark on this GPU (BENCH, picks the highest samples/s) -> train for SAMPLES samples -> W&B catch-up sync.
# Env: SAMPLES (192000, about 5.6 epochs), BENCH (16,32,48), RUN_NAME, RUN (the INSID3 box test job, for val prompts),
# PROMPTS (insid3 | synthetic), TRAIN_TARS (S3 prefix of insid3_train_masks.sh parts; without it, prep from scratch).
set -ex
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.57.3 opencv-python-headless einops scipy pandas pyarrow pillow wandb boto3
mkdir -p $W/data && aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $W/data
aws s3 sync --quiet s3://xray-hands/work/b0/jobs/${RUN:-insid3_box_v1}/out/s1024/masks $W/insid3_masks
if [ -n "${TRAIN_TARS:-}" ]; then  # parts from insid3_train_masks.sh: frames + GT masks + INSID3 masks
  mkdir -p $W/pa/train && for t in $(aws s3 ls $TRAIN_TARS/ | awk '/part_.*\.tar/{print $4}'); do
    aws s3 cp --quiet $TRAIN_TARS/$t - | tar -xf - -C $W/pa/train; done
else
  python3 scripts/insid3/prep_prompted_train.py --out $W/pa/train --workers $(nproc)
fi
du -sh $W/pa/train; ls $W/pa/train | grep -c _ins.png || true
A="--train $W/pa/train --val-data $W/data --insid3-masks $W/insid3_masks --workers ${WORKERS:-16} --prompts ${PROMPTS:-insid3}"
python3 scripts/insid3/train_prompted.py $A --out $W/bench --bench ${BENCH:-16,32,48} | tee $OUT/bench.txt
BS=$(grep BEST_BATCH $OUT/bench.txt | awk '{print $2}')
STEPS=$(( ${SAMPLES:-192000} / BS ))
python3 scripts/insid3/train_prompted.py $A --out $OUT/run --batch $BS --steps $STEPS --eval-every $(( STEPS / 4 )) \
  --save-every 500 --wandb --run-name ${RUN_NAME:-prompted_amodal_v1} ${ARGS:-}
# W&B catch-up (see scripts/b0/jobs/train.sh)
(cd $OUT/run && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
