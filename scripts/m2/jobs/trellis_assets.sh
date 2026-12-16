# TRELLIS.2 asset pilot (scripts/m2/trellis_assets.py) on a light GPU pod (default image: CUDA 12.4 devel, Ubuntu 22.04).
# The gated Hugging Face repos TRELLIS.2 points at are replaced: DINOv3 ViT-L/16 converted to transformers format from
# the official checkpoint (same file and hash check as the INSID3 jobs; the converter's forward-pass test must pass),
# background removal by BiRefNet (MIT) in place of RMBG-2.0. Text -> image by SDXL base (open).
# Env: LIMIT, PTYPE (TRELLIS pipeline type), DST (S3 copy of the outputs, default s3://xray-hands/work/m2/trellis_pilot).
set -ex
W=/workspace
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq python3-pip python3-dev git libjpeg-dev libgl1 libglib2.0-0 > /dev/null
python3 -m pip install -q --upgrade pip
python3 -m pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -q xformers==0.0.29.post2 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -q imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers==4.57.3 \
  pandas pyarrow zstandard kornia timm diffusers accelerate safetensors httpx huggingface_hub boto3
python3 -m pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
export TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
git clone -q https://github.com/microsoft/TRELLIS.2 $W/TRELLIS.2 && git -C $W/TRELLIS.2 checkout -q 75fbf0183001ed9876c8dbb35de6b68552ee08bd
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
# DINOv3 ViT-L/16 -> transformers format (gated on the Hub; converted from the official checkpoint, tested by the converter)
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
curl -sfL -o $W/conv_dinov3.py https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/dinov3_vit/convert_dinov3_vit_to_hf.py
python3 - $W $WF <<'EOF'
import sys, types, importlib.util, argparse
W, WF = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("conv", f"{W}/conv_dinov3.py"); m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.hf_hub_download = lambda repo_id, filename, **k: WF  # the local, hash-checked official checkpoint
m.convert_and_test_dinov3_checkpoint(argparse.Namespace(model_name="vitl16_lvd1689m", save_dir=f"{W}/dinov3_hf", push_to_hub=False))
EOF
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
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 scripts/m2/trellis_assets.py --trellis $W/TRELLIS.2 --pipeline $W/tr2_4b --pipeline-type ${PTYPE:-1024_cascade} \
  ${LIMIT:+--limit $LIMIT} --out $OUT 2> >(grep -v '%|' >&2)
aws s3 sync --quiet $OUT ${DST:-s3://xray-hands/work/m2/trellis_pilot}
