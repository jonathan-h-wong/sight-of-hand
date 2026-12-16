# Frozen WiLoR (hand detector + MANO regressor) on the M3 check frames (light GPU pod, light_gpu_bootstrap.sh):
# scripts/m3/wilor_check.py on SETS (space-separated name=s3://...data.tar box-test sets). Scoring offline
# (scripts/m3/analyze_wilor_check.py).
set -ex -o pipefail
W=/workspace
pip install -q uv && uv venv -q -p 3.10 $W/venv && . $W/venv/bin/activate
git clone -q --recursive https://github.com/rolpotamias/WiLoR.git $W/WiLoR
git -C $W/WiLoR log -1 --format='WiLoR commit %H %cd'
uv pip install -q "torch==2.4.*" "torchvision==0.19.*" --index-url https://download.pytorch.org/whl/cu121
# chumpy (MANO pickles) builds only without isolation, against an old numpy (it imports numpy.bool etc.)
uv pip install -q setuptools wheel pip "numpy==1.23.5"
uv pip install -q --no-build-isolation -r $W/WiLoR/requirements.txt
uv pip install -q pandas pyarrow boto3 opencv-python-headless dill "numpy==1.23.5"
mkdir -p $W/WiLoR/pretrained_models $W/WiLoR/mano_data
HF=https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models
for f in detector.pt wilor_final.ckpt; do curl -sfL -o $W/WiLoR/pretrained_models/$f $HF/$f; done
[ -f $W/WiLoR/pretrained_models/model_config.yaml ] || curl -sfL -o $W/WiLoR/pretrained_models/model_config.yaml $HF/model_config.yaml
ls -la $W/WiLoR/pretrained_models
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $W/mano.zip
python3 -c "import zipfile; z=zipfile.ZipFile('$W/mano.zip'); n=[x for x in z.namelist() if x.endswith('MANO_RIGHT.pkl')][0]; open('$W/WiLoR/mano_data/MANO_RIGHT.pkl','wb').write(z.read(n))"
for nv in ${SETS:-check=s3://xray-hands/work/m3/head_check/data.tar m3val=s3://xray-hands/work/m3/head_val/data.tar}; do
  n=${nv%%=*}; mkdir -p $W/sets/$n && aws s3 cp --quiet ${nv#*=} - | tar -xf - -C $W/sets/$n
  python3 $PWD/scripts/m3/wilor_check.py --data $W/sets/$n --wilor $W/WiLoR --out $OUT/$n
done
