# Paired Pixal3D stage 1 training (scripts/pair/train_pair.py) on a Pixal3D GPU pod (b0_gpu_bootstrap.sh).
# Inputs: the hand and object box-crop encodings (EH, EO: train_<i>.tar for i < NSHARDS, val.tar, crop_geo_*.parquet),
# the prep job's meta and object crop records (PREP), the two init LoRAs (INIT_HAND, INIT_OBJ: S3), optional amodal
# token channels (AMODAL: S3 prefix with train.tar / val.tar from prep_amodal.py).
# INIT_PAIR, RHO_POOL: see below. BENCH_SPLITS: time each --batch-split first (batch stays 8 pairs). Env: STEPS (6000), RUN_NAME (pair_v1), TRAIN_ARGS.
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}; T=s3://xray-hands/train/b0_dexycb_s0_v1
EH=${EH:-$T/encoded_box_hand}; EO=${EO:-$T/encoded_box_obj}; J=s3://xray-hands/work/b0/jobs/$JOB; N=${NSHARDS:-3}
mkdir -p $W/ch $W/co $W/geo
for E_D in "$EH $W/ch" "$EO $W/co"; do
  set -- $E_D
  # download to files in parallel (ranged multipart GETs); a single streamed pipe has crawled at <2 MB/s on some pods
  mkdir -p $W/dl
  for t in $(seq -f "train_%g" 0 $((N - 1))) val; do
    (f=$W/dl/$(basename $2)_$t.tar; aws s3 cp --quiet $1/$t.tar $f && tar -xf $f -C $2 && rm -f $f; echo "got $1/$t") &
  done
  for f in $(aws s3 ls $1/ | awk '/crop_geo_.*\.parquet/{print $4}'); do aws s3 cp --quiet $1/$f $W/geo/$(basename $2)_$f; done
done
wait
python3 - <<'PY'
import glob, os, pandas as pd
for root in ("/workspace/ch", "/workspace/co"):
    for d in sorted({os.path.dirname(f) for f in glob.glob(f"{root}/train/**/metadata.shard*.csv", recursive=True)}):
        fs = sorted(glob.glob(f"{d}/metadata.shard*.csv"))
        pd.concat([pd.read_csv(f) for f in fs]).to_csv(f"{d}/metadata.csv", index=False)
        print(d, len(fs), "shards ->", len(pd.read_csv(f"{d}/metadata.csv")), "rows")
PY
for f in meta_train.parquet meta_val.parquet obj_geo_train.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
INIT=""  # INIT_HAND / INIT_OBJ unset: that slot trains from scratch
if [ -n "${INIT_HAND:-}" ]; then aws s3 cp --quiet $INIT_HAND $W/init_hand.pt; INIT="$INIT --init-hand-lora $W/init_hand.pt"; fi
if [ -n "${INIT_OBJ:-}" ]; then aws s3 cp --quiet $INIT_OBJ $W/init_obj.pt; INIT="$INIT --init-obj-lora $W/init_obj.pt"; fi
# INIT_PAIR: start from a paired checkpoint (S3), e.g. pair_s0 for the noisy-depth fine-tune; RHO_POOL: S3 parquet of
# log rho residuals (column dlog) for --rho-jitter-pool
if [ -n "${INIT_PAIR:-}" ]; then aws s3 cp --quiet $INIT_PAIR $W/init_pair.pt; INIT="$INIT --init-pair $W/init_pair.pt"; fi
if [ -n "${RHO_POOL:-}" ]; then aws s3 cp --quiet $RHO_POOL $W/rho_pool.parquet; INIT="$INIT --rho-jitter-pool $W/rho_pool.parquet"; fi
AM=""
if [ -n "${AMODAL:-}" ]; then
  mkdir -p $W/am
  for s in train val; do aws s3 cp --quiet $AMODAL/$s.tar - | tar -xf - -C $W/am; done
  AM="--amodal-dir $W/am/train --val-amodal-dir $W/am/val"
fi
aws s3 sync --quiet $J/out/pair $OUT/pair || true
cd $PX
A="--hand-data $W/ch --obj-data $W/co --hand-geo $W/geo/ch_crop_geo_*.parquet --obj-geo $W/obj_geo_train.parquet $W/obj_geo_val.parquet \
  --meta $W/meta_train.parquet $W/meta_val.parquet --val-hand-data $W/ch --val-obj-data $W/co \
  $INIT $AM"
BS=""
# resume: reuse the split the first attempt's benchmark chose (the default split of 1 does not fit)
prev=$(aws s3 cp --quiet $J/out/bench_splits.txt - 2>/dev/null | sed -n 's/^chosen batch-split \([0-9]*\).*/\1/p' | tail -1)
[ -n "$prev" ] && [ -n "$(ls $OUT/pair/ckpts 2>/dev/null | head -1)" ] && { BS="--batch-split $prev"; echo "resume with $BS"; }
if [ -n "${BENCH_SPLITS:-}" ] && [ -z "$(ls $OUT/pair/ckpts 2>/dev/null | head -1)" ]; then
  best=""; bestt=""
  for s in $BENCH_SPLITS; do
    python3 /root/code/scripts/pair/train_pair.py $A --out $W/bench_$s --steps ${BENCH_STEPS:-40} --log-every 2 \
      --save-every 100000 --val-every 0 --batch-split $s ${TRAIN_ARGS:-} 2>&1 | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > $W/bench_$s.log || true
    grep -iE "error|out of memory|Traceback|grad check|dataset:" -A3 $W/bench_$s.log | tail -12 || true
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
python3 /root/code/scripts/pair/train_pair.py $A --out $OUT/pair --steps ${STEPS:-6000} --resume --wandb \
  --run-name ${RUN_NAME:-pair_v1} $BS ${TRAIN_ARGS:-}
ls -la $OUT/pair
(cd $OUT/pair && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
