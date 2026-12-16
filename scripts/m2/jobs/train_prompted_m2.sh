# M2 prompted amodal head (scripts/insid3/train_prompted.py), trained from scratch on renders only, on a light GPU
# pod. Training prompts: real INSID3 masks on the composited renders (insid3_m2.sh parts). Held out: the M2 val
# objects (synthetic, --synth-val; its INSID3 box errors -> jitter.json for the training crops) and, as a
# real-image transfer check only, M1's DexYCB box-test val frames with their INSID3 masks.
# Env: SRC (insid3_m2.sh DST), SAMPLES (192000, as v2), BENCH, RUN_NAME (m2v0_prompted_amodal), DROP_DUP (scene
# index.parquet: drop the aug_dup frames, whose INSID3 object prompts span both copies), PREG (--prompt-reg weight),
# BND / CMPL (--boundary-loss / --compact-loss weights), EVAL_ALSO (name=s3 ckpt,...: after training, those heads and
# this run's are scored together on DexYCB val with every box rule -> $OUT/eval_all/eval_rows.parquet).
set -ex
W=/workspace; SRC=${SRC:-s3://xray-hands/work/m2/prompted_v1}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.57.3 opencv-python-headless einops scipy pandas pyarrow pillow wandb boto3
mkdir -p $W/data $W/pa/train $W/pa/val
aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $W/data
aws s3 sync --quiet s3://xray-hands/work/b0/jobs/insid3_box_v1/out/s1024/masks $W/insid3_masks
for t in $(aws s3 ls $SRC/ | awk '/train_part_.*\.tar/{print $4}'); do aws s3 cp --quiet $SRC/$t - | tar -xf - -C $W/pa/train; done
for t in $(aws s3 ls $SRC/ | awk '/val_part_.*\.tar/{print $4}'); do aws s3 cp --quiet $SRC/$t - | tar -xf - -C $W/pa/val; done
if [ -n "${DROP_DUP:-}" ]; then  # DROP_DUP=<scene index.parquet>: drop frames with a duplicate copy of the object (aug_dup)
  aws s3 cp --quiet $DROP_DUP $W/scene_index.parquet
  python3 - $W/scene_index.parquet $W/pa/train $W/pa/val <<'EOF'
import sys, pandas as pd
from pathlib import Path
dup = set(pd.read_parquet(sys.argv[1]).query("aug_dup").key)
for d in sys.argv[2:]:
    for f in Path(d).glob("index*.parquet"):
        x = pd.read_parquet(f); y = x[~x.key.isin(dup)]; y.to_parquet(f)
        print(f"{f}: {len(x)} -> {len(y)} frames (dropped {len(x) - len(y)} aug_dup)")
EOF
fi
echo "train $(ls $W/pa/train | grep -c _ins.png) val $(ls $W/pa/val | grep -c _ins.png)"
A="--train $W/pa/train --val-data $W/data --insid3-masks $W/insid3_masks --synth-val $W/pa/val --workers ${WORKERS:-16} --prompts insid3"
python3 scripts/insid3/train_prompted.py $A --out $W/bench --bench ${BENCH:-16,32,48} | tee $OUT/bench.txt
BS=$(grep BEST_BATCH $OUT/bench.txt | awk '{print $2}'); BS=${BS:-16}  # the bench can die at its largest batch (OOM) before printing
STEPS=$(( ${SAMPLES:-192000} / BS ))
python3 scripts/insid3/train_prompted.py $A --out $OUT/run --batch $BS --steps $STEPS --eval-every $(( STEPS / 4 )) \
  --save-every 500 --wandb --run-name ${RUN_NAME:-m2v0_prompted_amodal} ${PREG:+--prompt-reg $PREG} ${BND:+--boundary-loss $BND} ${CMPL:+--compact-loss $CMPL} ${ARGS:-}
cp $OUT/run/jitter.json $OUT/jitter.json
(cd $OUT/run && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
if [ -n "${EVAL_ALSO:-}" ]; then
  mkdir -p $W/ck; E="this=$OUT/run/ckpt.pt"
  for x in ${EVAL_ALSO//,/ }; do aws s3 cp --quiet ${x#*=} $W/ck/${x%%=*}.pt; E="$E,${x%%=*}=$W/ck/${x%%=*}.pt"; done
  python3 scripts/insid3/train_prompted.py --eval-only $E --val-data $W/data --insid3-masks $W/insid3_masks --out $OUT/eval_all
fi
