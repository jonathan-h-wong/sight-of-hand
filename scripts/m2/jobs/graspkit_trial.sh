# GraspKit (openrobokit/graspkit, MIT) MANO tabletop grasps on prepared generated objects, on a light GPU pod.
# Inputs: PREP (S3 dir from scripts/m2/graspkit_prep.py, default s3://xray-hands/work/m2/graspkit_trial/prep).
# Env: SAMPLES (grasps per object, 64), ITERS (optimiser iterations, GraspKit default 6000), MASSES (0.01,real),
# DST (default s3://xray-hands/work/m2/graspkit_trial/out). Submit with pod env NVIDIA_DRIVER_CAPABILITIES=all so the
# NVIDIA Vulkan driver is mounted for SAPIEN.
set -ex
W=/workspace
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq python3-pip python3-dev python3-venv git libgl1 libglib2.0-0 \
  libvulkan1 vulkan-tools libegl1 > /dev/null
python3 -m pip install -q --upgrade pip setuptools wheel
python3 -m pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
git clone -q https://github.com/openrobokit/graspkit $W/graspkit
git -C $W/graspkit checkout -q 0cdfce2fde4da4b6c5676e539834adf83c8c2716
# versions from graspkit's uv.lock (robokit 1.0.1 breaks its motion planner import)
python3 -m pip install -q -e "$W/graspkit[maniskill]" robokit==1.0.0rc1 warp-lang==1.18.0 pytorch_kinematics==0.7.6 \
  mujoco==3.16.0 sapien==3.0.3 mani-skill==3.0.0b22 trimesh boto3
# SAPIEN renders through Vulkan: register the NVIDIA ICD if the image has none.
if [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
  mkdir -p /usr/share/vulkan/icd.d
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' \
    > /usr/share/vulkan/icd.d/nvidia_icd.json
fi
ls /usr/lib/x86_64-linux-gnu/ | grep -i -E 'nvidia|GLX' | head -20 || true
RENDER=1; vulkaninfo --summary 2>&1 | head -30 || RENDER=0
python3 -c "import sapien; sapien.render.RenderSystem(); print('sapien render ok')" || RENDER=0
echo "RENDER=$RENDER"
nvidia-smi --query-gpu=name,memory.total --format=csv
P=${PREP:-s3://xray-hands/work/m2/graspkit_trial/prep}; D=${DST:-s3://xray-hands/work/m2/graspkit_trial/out}
for i in $(seq 240); do aws s3 ls $P/READY > /dev/null && break; sleep 30; done  # prep may still be uploading
aws s3 sync --quiet $P $W/prep
cd $W/graspkit
python3 /root/code/scripts/m2/graspkit_trial.py --prep $W/prep --out $OUT --samples ${SAMPLES:-64} \
  ${ITERS:+--iters $ITERS} --masses ${MASSES:-0.01,real} --rendering $RENDER
aws s3 sync --quiet $OUT $D
