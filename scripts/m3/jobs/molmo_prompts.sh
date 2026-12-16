# Molmo3-8B prompt masks for amodal-head training / evaluation frames (light GPU pod, light_gpu_bootstrap.sh).
# Env: TARS (comma-separated s3:// frame tars -> s3://xray-hands/$OUT_PREFIX/<tar name> with <key>_ins.png),
#      OUT_PREFIX (default work/m3/molmo_prompts_v1), BOXTEST (space-separated name=s3://...data.tar box-test sets ->
#      s3://xray-hands/$OUT_PREFIX/boxtest/<name>.tar of <key>_{hand,obj}_k5.png), BATCH.
set -ex -o pipefail
W=/workspace
pip install -q uv && uv venv -q -p 3.11 $W/venv && . $W/venv/bin/activate
uv pip install -q "torch==2.11.*" "torchvision==0.26.*" --index-url https://download.pytorch.org/whl/cu126
uv pip install -q "transformers==5.26.*" accelerate "huggingface_hub[hf_xet]" pandas pyarrow scipy pillow boto3
R8=db451fdf86e5802c4ec6f391409c698752b1391f  # pinned, as in scripts/molmo3/jobs/molmo3_box_test.sh
for i in 1 2 3; do hf download allenai/Molmo3-8B --revision $R8 --local-dir $W/Molmo3-8B && break; sleep 30; done
P=${OUT_PREFIX:-work/m3/molmo_prompts_v1}
for nv in ${BOXTEST:-}; do
  n=${nv%%=*}; mkdir -p $W/bt/$n && aws s3 cp --quiet ${nv#*=} - | tar -xf - -C $W/bt/$n
  python3 scripts/m3/molmo_prompts.py --model $W/Molmo3-8B --layout boxtest --data $W/bt/$n --out $W/bt_out/$n \
    --batch ${BATCH:-16}
  tar -cf - -C $W/bt_out/$n . | aws s3 cp --quiet - s3://xray-hands/$P/boxtest/$n.tar
done
[ -z "${TARS:-}" ] || python3 scripts/m3/molmo_prompts.py --model $W/Molmo3-8B --layout train --tars "$TARS" \
  --out-prefix $P --batch ${BATCH:-16}
