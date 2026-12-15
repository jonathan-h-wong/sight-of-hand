# Molmo3 zero-shot segmentation on the INSID3 box-test queries, then the INSID3 vs Molmo3 comparison, on a light GPU
# pod (scripts/runpod/light_gpu_bootstrap.sh; PyTorch and Transformers installed here).
#   BOOT=scripts/runpod/light_gpu_bootstrap.sh \
#     bash scripts/runpod/b0_submit.sh molmo3_box_v1 scripts/molmo3/jobs/molmo3_box_test.sh "NVIDIA L40S" 14400 200
# Env: MODES (8B prompt modes), MODES_4B ("" skips the 4B run), CROPS24 (modes rerun with 24 crops on the 8B; "" skips),
#      DATA (prep_box_test.py tar), INSID3_RUN (box_test.py output with masks/), ARGS (extra molmo3_seg.py flags).
set -ex
W=/workspace
# transformers >= 5.26 (Molmo3 support) needs Python >= 3.11; the CUDA image's Python is 3.10
pip install -q uv && uv venv -q -p 3.11 $W/venv && . $W/venv/bin/activate
uv pip install -q "torch==2.11.*" "torchvision==0.26.*" --index-url https://download.pytorch.org/whl/cu126
uv pip install -q "transformers==5.26.*" accelerate "huggingface_hub[hf_xet]" pandas pyarrow scipy pillow matplotlib tabulate
python3 -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
mkdir -p $W/data && aws s3 cp --quiet ${DATA:-s3://xray-hands/work/insid3/box_test_v1/data.tar} - | tar -xf - -C $W/data
aws s3 sync --quiet --exclude 'vis/*' ${INSID3_RUN:-s3://xray-hands/work/b0/jobs/insid3_box_v1/out/s1024} $W/insid3_run
# pinned revisions (transformers-native checkpoints, Dec 2026)
R8=db451fdf86e5802c4ec6f391409c698752b1391f; R4=820a65da1a4174c20f04a7dbbea1c6ccccd8451a
for i in 1 2 3; do hf download allenai/Molmo3-8B --revision $R8 --local-dir $W/Molmo3-8B && break; sleep 30; done
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python3 scripts/molmo3/molmo3_seg.py --data $W/data --model $W/Molmo3-8B --modes ${MODES:-text,held,img1,imgtext1} \
  --out $OUT/molmo3_8b ${ARGS:-}
CMP="python3 scripts/molmo3/compare.py --data $W/data --insid3 $W/insid3_run --molmo m8=$OUT/molmo3_8b"
$CMP --out $OUT/compare  # first result as early as possible
if [ -n "${CROPS24-text}" ]; then
  python3 scripts/molmo3/molmo3_seg.py --data $W/data --model $W/Molmo3-8B --modes ${CROPS24-text} --max-crops 24 \
    --batch 4 --out $OUT/molmo3_8b_c24 ${ARGS:-}
  CMP="$CMP --molmo m8c24=$OUT/molmo3_8b_c24"
fi
if [ -n "${MODES_4B-text,held}" ]; then
  for i in 1 2 3; do hf download allenai/Molmo3-4B --revision $R4 --local-dir $W/Molmo3-4B && break; sleep 30; done
  python3 scripts/molmo3/molmo3_seg.py --data $W/data --model $W/Molmo3-4B --modes ${MODES_4B-text,held} \
    --out $OUT/molmo3_4b ${ARGS:-}
  CMP="$CMP --molmo m4=$OUT/molmo3_4b"
fi
$CMP --out $OUT/compare
