# Prompted amodal head v3 on Molmo3 prompts (light GPU pod, light_gpu_bootstrap.sh): DexYCB s0 train frames
# (work/insid3/prompted_train_v1) + M3 train frames (prep_prompted_m3.py: HO3D, HOI4D, ARCTIC), prompts = Molmo3
# "<side> hand" / "object the <side> hand is holding" (molmo_prompts.py). Validation: DexYCB box-test val and the M3
# held-out set (val splits + E2), both with Molmo3 prompts; the M3 set's final box errors -> jitter.json. Then v2 and v3
# side by side on both sets. Env: SAMPLES (400000), BENCH (32,48,64), RUN_NAME, MP (Molmo3 prompt prefix).
set -ex -o pipefail
W=/workspace; MP=${MP:-s3://xray-hands/work/m3/molmo_prompts_v1}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.57.3 opencv-python-headless einops scipy pandas pyarrow pillow wandb boto3 tabulate
T=$W/pa/train; mkdir -p $T
for t in $(aws s3 ls s3://xray-hands/work/insid3/prompted_train_v1/ | awk '/part_.*\.tar/{print $4}'); do
  aws s3 cp --quiet s3://xray-hands/work/insid3/prompted_train_v1/$t - | tar -xf - -C $T; done
aws s3 sync --quiet s3://xray-hands/work/m3/prompted_train_v1 $W/m3tars
for t in $W/m3tars/*.tar; do tar -xf $t -C $T && rm $t; done
find $T -name '*_ins.png' -delete  # DexYCB parts carry INSID3 prompts: Molmo3's replace them
aws s3 sync --quiet --exclude 'boxtest/*' $MP $W/mptars
for t in $W/mptars/*.tar; do tar -xf $t -C $T && rm $t; done
echo "frames $(ls $T | grep -c '\.jpg$'), Molmo3 prompts $(ls $T | grep -c '_ins\.png$')"
mkdir -p $W/dex $W/dex_mp $W/m3val $W/m3val_mp
aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $W/dex
aws s3 cp --quiet $MP/boxtest/dexycb.tar - | tar -xf - -C $W/dex_mp
aws s3 cp --quiet s3://xray-hands/work/m3/head_val/data.tar - | tar -xf - -C $W/m3val
aws s3 cp --quiet $MP/boxtest/m3val.tar - | tar -xf - -C $W/m3val_mp
A="--train $T --val-data $W/dex --insid3-masks $W/dex_mp --val-sets m3val=$W/m3val:$W/m3val_mp --workers ${WORKERS:-$(nproc)}"
python3 scripts/insid3/train_prompted.py $A --out $W/bench --bench ${BENCH:-32,48,64} | tee $OUT/bench.txt
BS=$(grep BEST_BATCH $OUT/bench.txt | awk '{print $2}')
STEPS=$(( ${SAMPLES:-400000} / BS ))
python3 scripts/insid3/train_prompted.py $A --out $OUT/run --batch $BS --steps $STEPS --eval-every $(( STEPS / 4 )) \
  --save-every 500 --jitter-set m3val --wandb --run-name ${RUN_NAME:-prompted_amodal_v3_molmo} ${ARGS:-}
aws s3 cp --quiet s3://xray-hands/work/b0/jobs/prompted_amodal_v2/out/run/ckpt.pt $W/v2.pt
python3 scripts/insid3/train_prompted.py --val-data $W/dex --insid3-masks $W/dex_mp --val-sets m3val=$W/m3val:$W/m3val_mp \
  --out $OUT/compare --eval-only v2=$W/v2.pt,v3=$OUT/run/ckpt.pt
(cd $OUT/run && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
