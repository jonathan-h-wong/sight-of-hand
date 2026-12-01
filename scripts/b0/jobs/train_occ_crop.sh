# C1 + decoded-occupancy loss: C1's stage 1 LoRA recipe (train.sh on the crop encoding) plus the decoded-occupancy loss,
# its 64^3 target from the frozen ss decoder on the GT latent (the crop train encodings keep no cells; train_b0.py
# --occ-target decoded). Env: PART (hand|obj), NSHARDS, STEPS (12000 = C1), OCC_ARGS (default --occ-loss 0.2
# --occ-ramp 2000), RUN_NAME, TRAIN_ARGS; BENCH_SPLITS (e.g. "1 2"): time each --batch-split for BENCH_STEPS steps and
# train with the fastest (the batch stays 8, so the recipe is C1's). First, ss_target_check.py on the val encoding:
# the decoded target vs the GT cells; the job stops if mean IoU < TARGET_MIN (0.95).
set -ex
T=s3://xray-hands/train/b0_dexycb_s0_v1
E=$T/encoded_crop_${PART:-hand}
J=s3://xray-hands/work/b0/jobs/$JOB
STAGE=ss64; N=${NSHARDS:-2}
OCC=${OCC_ARGS:---occ-loss 0.2 --occ-ramp 2000}
mkdir -p /workspace/b0 /workspace/val
aws s3 cp --quiet $E/val.tar - | tar -xf - -C /workspace/val --wildcards '*ss_latents/*' '*_1024_view/*'
for t in $(seq -f "train_%g" 0 $((N - 1))); do aws s3 cp --quiet $E/$t.tar - | tar -xf - -C /workspace/b0; done
[ $N = 1 ] || python3 - <<'P'
import glob, os, pandas as pd
for d in sorted({os.path.dirname(f) for f in glob.glob("/workspace/b0/train/**/metadata.shard*.csv", recursive=True)}):
    fs = sorted(glob.glob(f"{d}/metadata.shard*.csv"))
    pd.concat([pd.read_csv(f) for f in fs]).to_csv(f"{d}/metadata.csv", index=False)
    print(d, len(fs), "shards ->", len(pd.read_csv(f"{d}/metadata.csv")), "rows")
P
aws s3 sync --quiet $J/out/$STAGE $OUT/$STAGE || true
cd $PX
python3 /root/code/scripts/b0/ss_target_check.py --val /workspace/val/val --n 200 | tee $OUT/target_check.json
python3 -c "import json,sys; r=json.loads(open('$OUT/target_check.json').read().strip().splitlines()[-1]); sys.exit(0 if r['iou_mean'] >= ${TARGET_MIN:-0.95} else 1)"
BS=""
if [ -n "${BENCH_SPLITS:-}" ] && [ -z "$(ls $OUT/$STAGE/ckpts 2>/dev/null | head -1)" ]; then  # not on a resume
  best=""; bestt=""
  for s in $BENCH_SPLITS; do
    python3 /root/code/scripts/b0/train_b0.py --stage $STAGE --data /workspace/b0 --out /workspace/bench_$s --steps ${BENCH_STEPS:-60} \
      --log-every 2 --save-every 100000 --occ-target decoded $OCC ${TRAIN_ARGS:-} --batch-split $s 2>&1 \
      | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > /workspace/bench_$s.log || true
    grep -iE "error|out of memory" /workspace/bench_$s.log | tail -3 || true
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
python3 /root/code/scripts/b0/train_b0.py --stage $STAGE --data /workspace/b0 --out $OUT/$STAGE --steps ${STEPS:-12000} \
  --resume --wandb --run-name ${RUN_NAME:-c1occ_${PART}_ss64} --occ-target decoded $OCC ${TRAIN_ARGS:-} $BS
ls -la $OUT/$STAGE
# W&B catch-up (see train.sh)
(cd $OUT/$STAGE && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
