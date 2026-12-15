# M2 synthetic set v3c: the synth_scene_build.py scenes rendered with Blender Cycles (scanned-skin hand, GLB PBR
# materials, HDRI-only light) on a GPU pod (scripts/runpod/b0_submit.sh with BOOT=light_gpu_bootstrap.sh).
# Env: DEST (default s3://xray-hands/train/m2_scene_v3c), PART (i/n), SPLIT, TAG, LIMIT, WORKERS (Blender processes
# sharing the GPU), SAMPLES, ARGS.
set -ex
apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 \
  libsm6 libice6 libegl1 xz-utils > /dev/null
pip install -q trimesh embreex rtree scipy libigl pillow opencv-python-headless pygltflib pandas pyarrow boto3 s3fs
BV=4.2.23; curl -sL https://download.blender.org/release/Blender4.2/blender-$BV-linux-x64.tar.xz | tar -xJ -C /workspace
BL=/workspace/blender-$BV-linux-x64/blender
D=/workspace/data; mkdir -p $D/mano /workspace/hdri /workspace/hand_tex
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $D/mano/ && (cd $D/mano && python3 -m zipfile -e mano_v1_2.zip .)
aws s3 sync --quiet ${HAND_TEX:-s3://xray-hands/work/m2/hand_tex_v2}/ /workspace/hand_tex/
git clone -q --depth 1 https://github.com/jonathan-h-wong/sight-of-hand-eval /workspace/eval
export PYTHONPATH=$PWD:/workspace/eval
aws s3 ls s3://xray-hands/raw/polyhaven/hdri_2k/ | awk '{print $4}' | grep '\.hdr$' > /workspace/hdri.txt
python3 - <<'PY'
import random
names = set(open("scripts/m2/polyhaven_indoor.txt").read().split())
a = [l.strip() for l in open("/workspace/hdri.txt") if l.strip()]
ind = [x for x in a if x.rsplit("_", 1)[0] in names]
rest = [x for x in a if x not in set(ind)]
random.Random(0).shuffle(rest)
open("/workspace/hdri_pick.txt", "w").write("\n".join(ind + rest[:100]))
print(len(ind), "indoor +", min(100, len(rest)))
PY
xargs -P 16 -I{} aws s3 cp --quiet s3://xray-hands/raw/polyhaven/hdri_2k/{} /workspace/hdri/{} < /workspace/hdri_pick.txt
# one GPU smoke render before the run (fails fast if OptiX / CUDA is not usable)
$BL -b --python-expr "import bpy; p=bpy.context.preferences.addons['cycles'].preferences; p.refresh_devices(); \
print('DEVICES', [(d.name, d.type) for d in p.devices])" 2>&1 | grep DEVICES
# warm-up: one clip, one worker, to a local dir, so the OptiX / GPU-denoiser kernels are compiled and cached once
# before WORKERS Blenders start at the same time
python3 scripts/m2/synth_scene_build.py --out /workspace/warm --hdri /workspace/hdri --workers 1 --limit 1 --refs 1 \
  --mano-dir $D/mano/mano_v1_2/models --split val --renderer cycles --blender $BL --device GPU --samples 16 \
  --hand-tex /workspace/hand_tex --uv-dir /workspace/hand_tex --glb-dir /workspace/glb 2>&1 | tail -3
python3 scripts/m2/synth_scene_build.py --out ${DEST:-s3://xray-hands/train/m2_scene_v3c} --part ${PART:-0/1} \
  --hdri /workspace/hdri --workers ${WORKERS:-8} --mano-dir $D/mano/mano_v1_2/models ${LIMIT:+--limit $LIMIT} \
  ${SPLIT:+--split $SPLIT} ${TAG:+--tag $TAG} --seed ${SEED:-0} --renderer cycles --blender $BL --device GPU \
  --samples ${SAMPLES:-64} --hand-tex /workspace/hand_tex --uv-dir /workspace/hand_tex --glb-dir /workspace/glb ${ARGS:-}
