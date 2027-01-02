# Generated object assets (scripts/m2/trellis_catalog.py -> trellis_assets.py) on a light GPU pod (CUDA 12.4 devel image).
# The gated Hugging Face repos TRELLIS.2 points at are replaced: DINOv3 ViT-L/16 converted to transformers format from
# the official checkpoint (staged on S3, see below),
# background removal by BiRefNet (MIT) in place of RMBG-2.0. Text -> image by SDXL base (open).
# Env: CATALOG (full = trellis_catalog.py's look-alike groups, else the 20-object pilot list), SHARD / NSHARDS, CANDS
# (SDXL images per object), LIMIT, PTYPE (TRELLIS pipeline type), DST (outputs, default s3://xray-hands/work/m2/trellis_v1;
# objects already there are skipped, so a rerun resumes).
set -ex
W=/workspace
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq python3-pip python3-dev git libjpeg-dev libgl1 libglib2.0-0 > /dev/null
python3 -m pip install -q --upgrade pip setuptools wheel  # nvdiffrast's pyproject needs setuptools>=64 (Ubuntu ships 59)
python3 -m pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -q xformers==0.0.29.post2 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -q imageio imageio-ffmpeg tqdm easydict 'opencv-python-headless<5' ninja trimesh transformers==4.57.3 \
  pandas pyarrow zstandard kornia timm einops diffusers accelerate safetensors httpx huggingface_hub boto3
python3 -m pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
export TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
git clone -q https://github.com/microsoft/TRELLIS.2 $W/TRELLIS.2 && git -C $W/TRELLIS.2 checkout -q 75fbf0183001ed9876c8dbb35de6b68552ee08bd && git -C $W/TRELLIS.2 submodule update -q --init --recursive  # o-voxel needs third_party/eigen
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
# DINOv3 ViT-L/16 in transformers format (the Hub repo is gated): converted from the official checkpoint (sha256
# 8aa4cbdd...) with transformers' convert_dinov3_vit_to_hf.py, whose forward-pass test passed; same outputs under 4.57.3
aws s3 sync --quiet s3://xray-hands/work/m2/models/dinov3_vitl16_hf $W/dinov3_hf/vitl16_lvd1689m
python3 - $W <<'EOF'
import sys, json
from huggingface_hub import snapshot_download
W = sys.argv[1]
d = snapshot_download("microsoft/TRELLIS.2-4B", local_dir=f"{W}/tr2_4b")
p = json.load(open(f"{d}/pipeline.json"))
p["args"]["image_cond_model"]["args"]["model_name"] = f"{W}/dinov3_hf/vitl16_lvd1689m"
p["args"]["rembg_model"]["args"]["model_name"] = "ZhengPeng7/BiRefNet"
json.dump(p, open(f"{d}/pipeline.json", "w"), indent=2)
EOF
mkdir -p /tmp/ext
git clone -q -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/ext/nvdiffrast && python3 -m pip install -q /tmp/ext/nvdiffrast --no-build-isolation
git clone -q -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/ext/nvdiffrec && python3 -m pip install -q /tmp/ext/nvdiffrec --no-build-isolation
git clone -q --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/ext/CuMesh && python3 -m pip install -q /tmp/ext/CuMesh --no-build-isolation
git clone -q --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/ext/FlexGEMM && python3 -m pip install -q /tmp/ext/FlexGEMM --no-build-isolation
cp -r $W/TRELLIS.2/o-voxel /tmp/ext/o-voxel && python3 -m pip install -q /tmp/ext/o-voxel --no-build-isolation
pip install -q psutil
python3 -c 'import nvdiffrast.torch, o_voxel; print("extensions ok")'
python3 -c "import sys; sys.path.insert(0, '$W/TRELLIS.2'); from trellis2.pipelines import Trellis2ImageTo3DPipeline as P; P.from_pretrained('$W/tr2_4b'); print('pipeline loads')"
nvidia-smi --query-gpu=name,memory.total --format=csv
D=${DST:-s3://xray-hands/work/m2/trellis_v1}; SH=${SHARD:-0}; NS=${NSHARDS:-1}
CA=""; if [ "${CATALOG:-full}" = full ]; then python3 scripts/m2/trellis_catalog.py --out $W/catalog.csv; CA="--catalog $W/catalog.csv"; fi
aws s3 ls $D/glb/ | awk '{print $4}' | sed 's/\.glb$//' > $W/done.txt || true  # resume: skip objects already built
aws s3 sync --quiet $D/cands $OUT/cands --exclude '*.jpg' || true                # and reuse their SDXL candidates
TAG=$(printf %02d $SH)
for f in objects_$TAG.parquet inprogress_$TAG.txt kills_$TAG.txt; do aws s3 cp --quiet $D/$f $OUT/$f 2>/dev/null || true; done
echo "cgroup memory limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes)"
( while true; do sleep 300; aws s3 sync --quiet $OUT $D --exclude '*.tmp' || true
  echo "[mem] $(date -u +%T) used $(free -g | awk '/Mem/{print $3}') GB; cgroup $(( $(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes) / 1073741824 )) GB, peak $(( $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null || echo 0) / 1073741824 )) GB"
done ) &
for attempt in $(seq 1 ${ATTEMPTS:-15}); do  # a killed process resumes (objects_*.parquet, inprogress / kills files)
  python3 scripts/m2/trellis_assets.py $CA --trellis $W/TRELLIS.2 --pipeline $W/tr2_4b --pipeline-type ${PTYPE:-1024_cascade} \
    --candidates ${CANDS:-4} --shard $SH --n-shards $NS --done $W/done.txt ${LIMIT:+--limit $LIMIT} --out $OUT \
    --max-faces ${MAX_FACES:-1000000} 2> >(grep -v '%|' >&2) && break
  echo "attempt $attempt exited $?; resuming"
  aws s3 sync --quiet $OUT $D || true
done
aws s3 sync --quiet $OUT $D
