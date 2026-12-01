# INSID3 detections -> amodal mask model (scripts/insid3/amodal_from_insid3.py) on a light GPU pod
# (scripts/runpod/light_gpu_bootstrap.sh); needs an H100 (the prebuilt NATTEN wheel only has sm90 kernels: A40 and A100 fail). Env: RUN (the INSID3 box test job), SHOTS (5), HEAD (amodal_net checkpoint).
set -ex
W=/workspace
pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q "https://github.com/LDYang694/Storages/releases/download/20260430/natten-0.21.0+torch2.6cu124-cp310-cp310-linux_x86_64.whl"
pip install -q transformers==4.57.3 einops scipy pandas pyarrow pillow
git clone -q https://github.com/valeoai/NAF $W/NAF && git -C $W/NAF checkout -q 37f2dfc180f2de53d98bd601109c0da0dd6b0f43  # pinned
export NAF_DIR=$W/NAF
# NAF weights from the bucket (the GitHub release download is flaky); torch.hub then finds them in its cache
mkdir -p /root/.cache/torch/hub/checkpoints && aws s3 cp --quiet s3://xray-hands/work/insid3/weights/naf_release.pth /root/.cache/torch/hub/checkpoints/naf_release.pth
mkdir -p $W/data && aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $W/data
aws s3 sync --quiet s3://xray-hands/work/b0/jobs/${RUN:-insid3_box_v1}/out/s1024/masks $W/insid3_masks
aws s3 cp --quiet ${HEAD:-s3://xray-hands/work/amodal_net/runs/T512_1124_2241/best.pt} $W/amodal_head.pt
cd scripts/insid3
python3 amodal_from_insid3.py --data $W/data --insid3-masks $W/insid3_masks --shots ${SHOTS:-5} --head $W/amodal_head.pt \
  --out $OUT ${ARGS:-} 2> >(grep -v '%|' >&2)
