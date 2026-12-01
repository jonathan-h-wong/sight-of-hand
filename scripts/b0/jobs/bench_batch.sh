# Batch-size benchmark on the pod's own GPU, before a long training run: for each "BATCH:SPLIT" in BENCH, a short
# train_b0.py run (no W&B, throwaway output) timed between step WARM and step STEPS from wall-clock stamps on the
# trainer's step lines, with nvidia-smi sampled for utilization and memory. Prints samples/h and $ per 100K samples
# (COST_HR, default 4.39 = the H100 SXM rate seen on RunPod). Env: STAGE, ENC (encoded root, default the B0 cube), NSHARDS, BENCH, STEPS, WARM, COST_HR,
# TRAIN_ARGS (extra flags, e.g. --workers 12).
#   bash scripts/runpod/b0_submit.sh bench_c1 scripts/b0/jobs/bench_batch.sh "NVIDIA H100 80GB HBM3" 7200 300 \
#     STAGE=shape512 ENC=s3://xray-hands/train/b0_dexycb_s0_v1/encoded_crop_hand NSHARDS=2 BENCH="8:1 8:2 16:2 16:4 32:4"
set -ex
E=${ENC:-s3://xray-hands/train/b0_dexycb_s0_v1/encoded}
N=${NSHARDS:-1}
if [ $N = 1 ]; then TARS="train"; else TARS=$(seq -f "train_%g" 0 $((N - 1))); fi
mkdir -p /workspace/b0 && for t in $TARS; do aws s3 cp --quiet $E/$t.tar - | tar -xf - -C /workspace/b0; done
[ $N = 1 ] || python3 - <<'P'
import glob, os, pandas as pd
for d in sorted({os.path.dirname(f) for f in glob.glob("/workspace/b0/train/**/metadata.shard*.csv", recursive=True)}):
    pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/metadata.shard*.csv"))]).to_csv(f"{d}/metadata.csv", index=False)
P
cd $PX
STEPS=${STEPS:-120}; WARM=${WARM:-40}
R=$OUT/bench_${STAGE}.tsv
echo -e "batch\tsplit\tsamples_per_h\tsteps_per_h\tgpu_util_mean\tmem_max_mib\tusd_per_100k_samples\tstatus" > $R
for cfg in ${BENCH:-8:1 8:2 16:2 16:4}; do
  b=${cfg%%:*}; s=${cfg#*:}; L=/workspace/bench_${b}_${s}.log
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 1000 > /workspace/smi.txt &
  SMI=$!
  set +e
  python3 /root/code/scripts/b0/train_b0.py --stage $STAGE --data /workspace/b0 --out /workspace/bench_out_${b}_${s} \
    --steps $STEPS --log-every 2 --batch $b --batch-split $s --save-every 100000 ${TRAIN_ARGS:-} 2>&1 \
    | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > $L
  rc=${PIPESTATUS[0]}
  set -e
  kill $SMI || true
  python3 - "$L" $b $s $STEPS $WARM ${COST_HR:-4.39} $rc >> $R <<'P'
import re, sys
L, b, s, steps, warm, cost, rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
t = {}
for line in open(L, errors="replace"):
    m = re.search(r"Step: (\d+)/", line)
    if m:
        t[int(m.group(1))] = float(line.split()[0])
smi = [tuple(map(float, x.split(","))) for x in open("/workspace/smi.txt") if x.count(",") == 1]
smi = smi[len(smi) // 3:]  # past startup / data loading
util = sum(u for u, _ in smi) / max(len(smi), 1)
mem = max((m for _, m in smi), default=0)
ks = sorted(k for k in t if k >= warm)
if len(ks) >= 2 and rc == "0":
    sph = (ks[-1] - ks[0]) / (t[ks[-1]] - t[ks[0]]) * 3600
    print(f"{b}\t{s}\t{sph * b:.0f}\t{sph:.0f}\t{util:.0f}\t{mem:.0f}\t{cost / (sph * b) * 1e5:.2f}\tok")
else:
    oom = "out of memory" in open(L, errors="replace").read().lower()
    print(f"{b}\t{s}\t\t\t{util:.0f}\t{mem:.0f}\t\t{'oom' if oom else 'failed rc=' + rc}")
P
  rm -rf /workspace/bench_out_${b}_${s}
done
cat $R
