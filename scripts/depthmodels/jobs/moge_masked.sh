# MoGe-2 / MoGe-3 depth on the DexYCB lcd_v1 benchmark frames' hand and object pixels (light GPU bootstrap).
# Env: FRAMES (S3 tar of <key>.jpg/.png/.npz), MODELS (space-separated "hf_id:v2|v3").
set -ex -o pipefail
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126  # triton 3.5: FlexGEMM (MoGe-3) needs dtype.itemsize
# The MoGe package pins its own torch index; clone it and install its runtime deps without touching torch.
PY="python3 -m pip install -q"
git clone -q https://github.com/microsoft/MoGe.git $W/MoGe
$PY -U pip setuptools wheel   # the image's setuptools cannot read the git deps' pyproject metadata
$PY "numpy>=2" opencv-python-headless scipy pillow matplotlib "trimesh>=4.11" huggingface-hub requests tqdm click
$PY --no-deps "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
$PY --no-deps "pipeline @ git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4"
$PY --no-build-isolation --no-deps "git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf" || echo "FlexGEMM install failed (MoGe-3 may not run)"
export PYTHONPATH=$W/MoGe:${PYTHONPATH:-}
python3 -c "import moge.model.v2; print('moge v2 ok')"
python3 -c "import moge.model.v3; print('moge v3 ok')" || echo "moge v3 import failed"
mkdir -p $W/f && aws s3 cp --quiet $FRAMES - | tar -xf - -C $W/f
for m in $MODELS; do
  python3 scripts/depthmodels/moge_masked.py --frames $W/f/frames --model ${m%%:*} --version ${m##*:} --out $OUT/moge || echo "FAILED $m"
done
