# GraspKit grasp set on the TRELLIS catalog (one shard of its objects), on a light GPU pod with many vCPUs:
#   1. prep      graspkit_prep.py per object (CoACD collision, rest pose, mass), each under a time limit (a stalled
#                CoACD skips its object); objects whose collision misses the visual surface are rejected there
#   2. grasps    graspkit_trial.py in chunks of CHUNK objects: SAMPLES grasps each, squeeze 0.5, real mass
#   3. clips     graspkit_clips.py: MANO clips + contact audit + shell-crossing check, split by look-alike group
# Inputs: TRELLIS (trellis_assets.py output: glb/, objects_*.parquet). Outputs under DST: prep/<name>/, trial/,
# clips_<shard>/ (index.parquet, clips.parquet, clips/*.npz). Submit with pod env NVIDIA_DRIVER_CAPABILITIES=all.
# Env: SHARD, NSHARDS, SAMPLES (128), CHUNK (16), PREP_TIMEOUT (s, 1500), VAL_GROUPS.
set -ex
W=/workspace; C=/root/code
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq python3-pip python3-dev python3-venv git libgl1 libglib2.0-0 \
  libvulkan1 vulkan-tools libegl1 > /dev/null
python3 -m pip install -q --upgrade pip setuptools wheel
python3 -m pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
git clone -q https://github.com/openrobokit/graspkit $W/graspkit
git -C $W/graspkit checkout -q 0cdfce2fde4da4b6c5676e539834adf83c8c2716
python3 -m pip install -q -e "$W/graspkit[maniskill]" robokit==1.0.0rc1 warp-lang==1.18.0 pytorch_kinematics==0.7.6 \
  mujoco==3.16.0 sapien==3.0.3 mani-skill==3.0.0b22 trimesh boto3 coacd shapely fast_simplification libigl embreex \
  rtree pandas pyarrow scipy
# warp-lang 1.18 needs a CUDA 13 host driver (pods pick hosts via CUDA_VERSIONS); stop here instead of after prep
python3 -c "import warp as wp; wp.init(); assert wp.is_cuda_available(), \"warp sees no CUDA device\""
if [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
  mkdir -p /usr/share/vulkan/icd.d
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' \
    > /usr/share/vulkan/icd.d/nvidia_icd.json
fi
RENDER=1; python3 -c "import sapien; sapien.render.RenderSystem(); print('sapien render ok')" || RENDER=0
# nproc shows the host's CPUs; the pod's share is the cgroup quota (128 prep processes aborted in thread creation)
Q=$(awk '{if ($1 == "max") print 0; else print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null || echo 0)
NP=$(( Q > 0 ? Q : $(nproc) )); NP=$(( NP > 32 ? 32 : NP ))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo "RENDER=$RENDER vCPU $(nproc) quota $Q -> $NP workers"
git clone -q --depth 1 https://github.com/jonathan-h-wong/sight-of-hand-eval $W/eval
mkdir -p $W/mano && aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $W/mano/ && (cd $W/mano && python3 -m zipfile -e mano_v1_2.zip .)
T=${TRELLIS:-s3://xray-hands/work/m2/trellis_v1}; D=${DST:-s3://xray-hands/work/m2/gk_v1}; SH=${SHARD:-0}; NS=${NSHARDS:-1}
mkdir -p $W/glb $W/prep $W/trial
for f in $(aws s3 ls $T/ | awk '/objects_.*\.parquet/{print $4}'); do aws s3 cp --quiet $T/$f $W/$f; done
python3 - <<PY
import glob, pandas as pd
c = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("$W/objects_*.parquet"))])
c = c[c.status.isin(["ok", "multi_part"])].sort_values("name")  # prep filters pieces itself
names = c["name"].tolist()[$SH::$NS]
open("$W/names.txt", "w").write("\n".join(names) + "\n")
print(len(c), "ok objects;", len(names), "in shard $SH/$NS")
PY
while read n; do echo "$T/glb/$n.glb"; done < $W/names.txt | xargs -P 16 -I{} aws s3 cp --quiet {} $W/glb/
aws s3 sync --quiet $D/prep $W/prep || true  # resume
# 1. prep: one process per object, time-limited
CAT=$(ls $W/objects_*.parquet | paste -sd,)
mkdir -p $W/preplog; export W PREP_TIMEOUT=${PREP_TIMEOUT:-1500}
for m in numpy trimesh igl coacd fast_simplification embreex scipy.spatial shapely rtree; do  # which import segfaults
  python3 -X faulthandler -c "import $m; print('import $m ok', getattr($m, '__version__', ''))" 2>&1 | tail -3; done
python3 -c "import numpy, sys; print(sys.version, numpy.__version__)"
echo "prep smoke:"; timeout 900 python3 -X faulthandler $C/scripts/m2/graspkit_prep.py --glb-dir $W/glb --out $W/prep --catalog $CAT \
  --only $(head -1 $W/names.txt) --workers 1 2>&1 | tail -20 || true
xargs -P $NP -I{} sh -c 'timeout $PREP_TIMEOUT python3 "$@" > $W/preplog/{}.log 2>&1 || { echo "prep {} failed:"; tail -5 $W/preplog/{}.log; }' _ $C/scripts/m2/graspkit_prep.py --glb-dir $W/glb --out $W/prep \
  --catalog $CAT --only {} --workers 1 < $W/names.txt || true
echo "prepped $(ls $W/prep/*/meta.json | wc -l), rejected $(ls $W/prep/*/rejected.json 2>/dev/null | wc -l)"
aws s3 sync --quiet $W/prep $D/prep
# 2. grasps, CHUNK objects at a time
ls -d $W/prep/*/ | while read p; do [ -f $p/meta.json ] && basename $p; done | grep -x -F -f $W/names.txt > $W/ok.txt
split -l ${CHUNK:-16} -d $W/ok.txt $W/chunk_
cd $W/graspkit
for ch in $W/chunk_*; do
  k=$(basename $ch); mkdir -p $W/cp/$k
  while read n; do ln -sfn $W/prep/$n $W/cp/$k/$n; done < $ch
  [ -f $W/trial/$k.done ] && continue
  python3 $C/scripts/m2/graspkit_trial.py --prep $W/cp/$k --out $W/trial/$k --samples ${SAMPLES:-128} \
    --masses real --squeeze 0.5 --rendering $RENDER && touch $W/trial/$k.done || echo "chunk $k failed"
  aws s3 sync --quiet $W/trial $D/trial_$SH
done
mkdir -p $W/all && cp $W/trial/chunk_*/squeeze_0.5/mass_real/*.npz $W/all/
# 3. clips
cd $C/scripts/m2
PYTHONPATH=$W/eval:$W/graspkit python3 graspkit_clips.py --trial $W/all --prep $W/prep --out $W/clips --mano $W/mano/mano_v1_2/models \
  --workers $NP --val-groups ${VAL_GROUPS:-candle,padlock,stapler,tape_measure,teapot,computer_mouse,yogurt_cup,marker}
aws s3 sync --quiet $W/clips $D/clips_$SH
cp -r $W/clips/summary.json $OUT/ 2>/dev/null || true
