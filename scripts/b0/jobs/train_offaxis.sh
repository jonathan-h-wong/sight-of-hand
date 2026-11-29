# C1 "unwarped" (off-axis) variant: one LoRA stage on the C1 crop latents conditioned on the original padded frame
# (scripts/b0/build_offaxis.py, sight_of_hand.b0.offaxis). Env: PART (hand|obj), NSHARDS (crop train shards), STAGE,
# STEPS, RUN_NAME, TRAIN_ARGS; BENCH_SPLITS (e.g. "2 4"): time each --batch-split for BENCH_STEPS steps on this pod
# first and train with the fastest (the batch itself stays as given, so the recipe is unchanged).
set -ex
T=s3://xray-hands/train/b0_dexycb_s0_v1
J=s3://xray-hands/work/b0/jobs/$JOB
PART=${PART:-hand}; N=${NSHARDS:-2}
mkdir -p /workspace/ch /workspace/b0
for t in $(seq -f "train_%g" 0 $((N - 1))); do
  aws s3 cp --quiet $T/encoded_crop_$PART/$t.tar - | tar -xf - -C /workspace/ch --wildcards '*_latents/*'
done
python3 - <<'P'
import glob, os, pandas as pd
for d in sorted({os.path.dirname(f) for f in glob.glob("/workspace/ch/train/**/metadata.shard*.csv", recursive=True)}):
    pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/metadata.shard*.csv"))]).to_csv(f"{d}/metadata.csv", index=False)
    print(d, len(pd.read_csv(f"{d}/metadata.csv")), "rows")
P
aws s3 cp --quiet $T/encoded/train.tar - | tar -xf - -C /workspace/b0 --wildcards 'train/renders_cond/*'
python3 /root/code/scripts/b0/build_offaxis.py --crop /workspace/ch/train --b0 /workspace/b0/train --out /workspace/ua/train
aws s3 sync --quiet $J/out/$STAGE $OUT/$STAGE || true
cd $PX
BS=""
if [ -n "${BENCH_SPLITS:-}" ] && [ -z "$(ls $OUT/$STAGE/ckpts 2>/dev/null | head -1)" ]; then  # not on a resume
  best=""; bestt=""
  for s in $BENCH_SPLITS; do
    python3 /root/code/scripts/b0/train_b0.py --stage $STAGE --data /workspace/ua --out /workspace/bench_$s --steps ${BENCH_STEPS:-60} \
      --log-every 2 --save-every 100000 --offaxis ${TRAIN_ARGS:-} --batch-split $s 2>&1 \
      | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > /workspace/bench_$s.log || true
    t=$(python3 - /workspace/bench_$s.log <<'P'
import re, sys
t = {int(m.group(1)): float(l.split()[0]) for l in open(sys.argv[1], errors="replace") if (m := re.search(r"Step: (\d+)/", l))}
k = sorted(x for x in t if x >= 20)
print(f"{(t[k[-1]] - t[k[0]]) / (k[-1] - k[0]):.4f}" if len(k) >= 2 else "")
P
)
    echo "bench split $s: ${t:-failed} s/step" | tee -a $OUT/bench_splits_$STAGE.txt
    rm -rf /workspace/bench_$s
    if [ -n "$t" ] && { [ -z "$bestt" ] || python3 -c "import sys; sys.exit(0 if $t < $bestt else 1)"; }; then best=$s; bestt=$t; fi
  done
  [ -n "$best" ] && BS="--batch-split $best" && echo "chosen batch-split $best ($bestt s/step)" | tee -a $OUT/bench_splits_$STAGE.txt
fi
python3 /root/code/scripts/b0/train_b0.py --stage $STAGE --data /workspace/ua --out $OUT/$STAGE --steps ${STEPS:-8000} \
  --resume --wandb --run-name ${RUN_NAME:-c1u_${PART}_$STAGE} --offaxis ${TRAIN_ARGS:-} $BS
ls -la $OUT/$STAGE
# W&B catch-up (see train.sh)
(cd $OUT/$STAGE && [ -d wandb ] && timeout 1800 wandb sync --sync-all) || echo "wandb catch-up sync failed (non-fatal)"
