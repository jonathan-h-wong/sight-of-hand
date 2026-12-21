# MoGe-2 / MoGe-3 depth on the DexYCB lcd_v1 benchmark frames' hand and object pixels (light GPU bootstrap).
# Env: FRAMES (S3 tar of <key>.jpg/.png/.npz), MODELS (space-separated "hf_id:v2|v3").
set -ex -o pipefail
W=/workspace
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q "git+https://github.com/microsoft/MoGe.git" pillow
mkdir -p $W/f && aws s3 cp --quiet $FRAMES - | tar -xf - -C $W/f
for m in $MODELS; do
  python3 scripts/depthmodels/moge_masked.py --frames $W/f/frames --model ${m%%:*} --version ${m##*:} --out $OUT/moge || echo "FAILED $m"
done
