# Joint flow training (scripts/joint/train_joint.py) on a Pixal3D GPU pod (b0_gpu_bootstrap.sh). Inputs: the box-crop
# object train encoding (ENC, NSHARDS), the prep job's hand data (PREP), the object-only stage 1 LoRA (INIT_OBJ, S3)
# and the phase 0 hand head (INIT_HAND, S3, optional). BENCH_SPLITS: time each --batch-split first (batch stays 8).
# Env: STEPS (6000), RUN_NAME (joint_v1), TRAIN_ARGS.
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}; E=${ENC:-s3://xray-hands/train/b0_dexycb_s0_v1/encoded_box_obj}
J=s3://xray-hands/work/b0/jobs/$JOB; N=${NSHARDS:-3}
mkdir -p $W/b0 $W/jh $W/hamer
for t in $(seq -f "train_%g" 0 $((N - 1))); do aws s3 cp --quiet $E/$t.tar - | tar -xf - -C $W/b0; done
[ $N = 1 ] || python3 - <<'PY'
import glob, os, pandas as pd
for d in sorted({os.path.dirname(f) for f in glob.glob("/workspace/b0/train/**/metadata.shard*.csv", recursive=True)}):
    fs = sorted(glob.glob(f"{d}/metadata.shard*.csv"))
    pd.concat([pd.read_csv(f) for f in fs]).to_csv(f"{d}/metadata.csv", index=False)
    print(d, len(fs), "shards ->", len(pd.read_csv(f"{d}/metadata.csv")), "rows")
PY
for t in $(aws s3 ls $P/ | awk '/hand_train_.*\.tar/{print $4}'); do aws s3 cp --quiet $P/$t - | tar -xf - -C $W/jh; done
aws s3 cp --quiet $P/state_stats.json $W/state_stats.json
REV=aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a
curl -sfL -o $W/hamer/hamer.ckpt https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
curl -sfL -o $W/hamer/mano_mean_params.npz https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/data/mano_mean_params.npz
aws s3 cp --quiet $INIT_OBJ $W/init_obj.pt
IH=""; [ -n "${INIT_HAND:-}" ] && aws s3 cp --quiet $INIT_HAND $W/init_hand.pt && IH="--init-hand $W/init_hand.pt"
aws s3 sync --quiet $J/out/joint $OUT/joint || true
cd $PX
A="--data $W/b0 --hand-dir $W/jh --stats $W/state_stats.json --hamer $W/hamer --mano /workspace/data/mano/mano_v1_2/models --init-obj-lora $W/init_obj.pt $IH"
BS=""
if [ -n "${BENCH_SPLITS:-}" ] && [ -z "$(ls $OUT/joint/ckpts 2>/dev/null | head -1)" ]; then
  best=""; bestt=""
  for s in $BENCH_SPLITS; do
    python3 /root/code/scripts/joint/train_joint.py $A --out $W/bench_$s --steps ${BENCH_STEPS:-40} --log-every 2 \
      --save-every 100000 --batch-split $s ${TRAIN_ARGS:-} 2>&1 | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > $W/bench_$s.log || true
    grep -iE "error|out of memory|Traceback" -A3 $W/bench_$s.log | tail -8 || true
    t=$(python3 - $W/bench_$s.log <<'PY'
import re, sys
t = {int(m.group(1)): float(l.split()[0]) for l in open(sys.argv[1], errors="replace") if (m := re.search(r"Step: (\d+)/", l))}
k = sorted(x for x in t if x >= 16)
print(f"{(t[k[-1]] - t[k[0]]) / (k[-1] - k[0]):.4f}" if len(k) >= 2 else "")
PY
)
    echo "bench split $s: ${t:-failed} s/step" | tee -a $OUT/bench_splits.txt
    rm -rf $W/bench_$s
    if [ -n "$t" ] && { [ -z "$bestt" ] || python3 -c "import sys; sys.exit(0 if $t < $bestt else 1)"; }; then best=$s; bestt=$t; fi
  done
  [ -n "$best" ] || { echo "every batch split failed"; exit 1; }
  BS="--batch-split $best"; echo "chosen batch-split $best ($bestt s/step)" | tee -a $OUT/bench_splits.txt
fi
python3 /root/code/scripts/joint/train_joint.py $A --out $OUT/joint --steps ${STEPS:-6000} --resume --wandb \
  --run-name ${RUN_NAME:-joint_v1} $BS ${TRAIN_ARGS:-}
ls -la $OUT/joint
(cd $OUT/joint && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
