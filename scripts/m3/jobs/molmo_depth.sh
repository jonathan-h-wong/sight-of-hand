# Molmo3-8B metric depth on the M3 held-out eval frames (scripts/m3/molmo_depth.py run): 3D boxes for the hand and the
# held object (FoV from K) and depth at points in each part's label region. Light GPU pod
# (BOOT=scripts/runpod/light_gpu_bootstrap.sh); data from `molmo_depth.py prep`, scored offline (`score`).
set -ex -o pipefail
W=/workspace
pip install -q uv && uv venv -q -p 3.11 $W/venv && . $W/venv/bin/activate
uv pip install -q "torch==2.11.*" "torchvision==0.26.*" --index-url https://download.pytorch.org/whl/cu126
uv pip install -q "transformers==5.26.*" accelerate "huggingface_hub[hf_xet]" pandas pyarrow scipy pillow boto3
mkdir -p $W/data && aws s3 cp --quiet ${DATA:-s3://xray-hands/work/m3/depth_test/molmo_data.tar} - | tar -xf - -C $W/data
R8=db451fdf86e5802c4ec6f391409c698752b1391f  # pinned, as scripts/m3/jobs/molmo_check.sh
for i in 1 2 3; do hf download allenai/Molmo3-8B --revision $R8 --local-dir $W/Molmo3-8B && break; sleep 30; done
python3 scripts/m3/molmo_depth.py run --data $W/data --model $W/Molmo3-8B --out $OUT/molmo_depth ${ARGS:-}
