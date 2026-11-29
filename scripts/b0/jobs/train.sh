# One LoRA stage on the train encoding. Env: STAGE (ss64|shape512|shape1024), STEPS, TRAIN_ARGS (extra flags),
# ENC (encoded root; default the B0 cube, e.g. .../encoded_crop_hand for C1), AMODAL_PART (hand|obj: extract that part's
# amodal mask maps; pass --amodal-cond 4 in TRAIN_ARGS).
# Resumes from the LoRA checkpoints already synced to this job's S3 out/ (a restarted pod picks up where it stopped).
set -ex
E=${ENC:-s3://xray-hands/train/b0_dexycb_s0_v1/encoded}
J=s3://xray-hands/work/b0/jobs/$JOB
# NSHARDS > 1: the train encoding is in train_<i>.tar shards (encode.sh SHARD=i/n), each with metadata.shard<i>.csv
N=${NSHARDS:-1}
if [ $N = 1 ]; then TARS="train"; else TARS=$(seq -f "train_%g" 0 $((N - 1))); fi
for t in $TARS; do until aws s3 ls $E/encode_summary_${t}.json > /dev/null; do sleep 30; done; done  # written after the tar
mkdir -p /workspace/b0 && for t in $TARS; do aws s3 cp --quiet $E/$t.tar - | tar -xf - -C /workspace/b0; done
[ $N = 1 ] || python3 - <<'P'
import glob, os, pandas as pd
for d in sorted({os.path.dirname(f) for f in glob.glob("/workspace/b0/train/**/metadata.shard*.csv", recursive=True)}):
    fs = sorted(glob.glob(f"{d}/metadata.shard*.csv"))
    pd.concat([pd.read_csv(f) for f in fs]).to_csv(f"{d}/metadata.csv", index=False)
    print(d, len(fs), "shards ->", len(pd.read_csv(f"{d}/metadata.csv")), "rows")
P
if [ -n "${AMODAL_PART:-}" ]; then  # amodal mask maps (gen_amodal_masks.sh) over this part's crop encoding
  M=s3://xray-hands/train/b0_dexycb_s0_v1/amodal_masks_v1
  for t in $(aws s3 ls $M/ | awk '{print $4}' | grep "^${AMODAL_PART}_train"); do aws s3 cp --quiet $M/$t - | tar -xf - -C /workspace/b0; done
  echo "mask maps: $(find /workspace/b0/train/renders_cond -name view00_mask.png | wc -l)"
fi
aws s3 sync --quiet $J/out/$STAGE $OUT/$STAGE || true
cd $PX
python3 /root/code/scripts/b0/train_b0.py --stage $STAGE --data /workspace/b0 --out $OUT/$STAGE --steps ${STEPS:-20000} \
  --resume --wandb --run-name ${RUN_NAME:-b0_$STAGE} ${TRAIN_ARGS:-}
ls -la $OUT/$STAGE
# W&B catch-up: upload any run in this stage's wandb/ dir not already synced (a dropped connection or an offline run);
# --sync-all skips synced runs, and a failure here never fails the job
(cd $OUT/$STAGE && [ -d wandb ] && timeout 1800 wandb sync --sync-all) || echo "wandb catch-up sync failed (non-fatal)"
