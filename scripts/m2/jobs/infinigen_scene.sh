# M2 Infinigen set (ig1): the synth_scene_build.py scenes (GraspXL / ForeHOI grasps, Objaverse objects kept by
# objv_filter.py, scanned-skin hand, arm, distractors, occluders) rendered with Cycles inside Infinigen rooms
# (--renderer infinigen: tabletop placement, ceiling panels, filtered Objaverse clutter, exposure on the hand), on a
# GPU pod (scripts/runpod/b0_submit.sh with BOOT=light_gpu_bootstrap.sh). Rooms: infinigen_rooms.sh
# (rooms_v1/<split>/, train and val rooms disjoint); clutter: kept GLBs of the clip's own split.
# Env: DEST (s3://xray-hands/train/m2_scene_ig1), SPLIT (train | val), PART (i/n), TAG, LIMIT, WORKERS (Blenders
# sharing the GPU, 6), SAMPLES (64), NCLUTTER (GLBs per split, 300), PDUP (duplicate-object rate; 0 for ig2), PFAR / FARR (far-hand
# frames: rate, pull-back range in m), ARGS; ig2: GRASPS=gxl SRC=<gxl_tabletop.py index>
# KEEP=<its objv_filter scores>; GraspKit: GRASPS=gk SRC=<graspkit_clips.py output> GK_PREP=<graspkit_prep.py output>.
set -ex
W=/workspace; SPLIT=${SPLIT:-train}
for i in 1 2 3; do  # retried on other mirrors: archive.ubuntu.com served corrupt files (hash sum mismatch)
  apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 \
    libsm6 libice6 libegl1 xz-utils libglib2.0-0 libgomp1 > /dev/null && break
  apt-get clean; rm -rf /var/lib/apt/lists/*; sleep 20; [ $i = 3 ] && exit 1
  m=$([ $i = 1 ] && echo http://mirrors.edge.kernel.org/ubuntu || echo http://mirror.math.princeton.edu/pub/ubuntu)
  sed -i -E "s#http://[a-z.]*(archive|security)\.ubuntu\.com/ubuntu/?#$m/#g; s#http://mirrors\.edge\.kernel\.org/ubuntu/#$m/#g" \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.list 2>/dev/null || true
done
pip install -q trimesh embreex rtree scipy libigl pillow opencv-python-headless pygltflib pandas pyarrow boto3 s3fs
BV=4.2.23; curl -sL https://download.blender.org/release/Blender4.2/blender-$BV-linux-x64.tar.xz | tar -xJ -C $W
BL=$W/blender-$BV-linux-x64/blender
D=$W/data; mkdir -p $D/mano $W/hdri $W/hand_tex $W/rooms $W/glb $W/clutter/$SPLIT
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $D/mano/ && (cd $D/mano && python3 -m zipfile -e mano_v1_2.zip .)
aws s3 sync --quiet ${HAND_TEX:-s3://xray-hands/work/m2/hand_tex_v2}/ $W/hand_tex/
aws s3 sync --quiet s3://xray-hands/work/m2/infinigen/rooms_v1/$SPLIT/ $W/rooms/
echo "$(ls $W/rooms/*.blend | wc -l) $SPLIT rooms"
git clone -q --depth 1 https://github.com/jonathan-h-wong/sight-of-hand-eval $W/eval
export PYTHONPATH=$PWD:$W/eval
[ "${GRASPS:-}" = gk ] || KEEP=${KEEP:-s3://xray-hands/work/m2/objv_filter/scores.parquet}  # clips / distractors kept
if [ "${GRASPS:-}" = gk ]; then  # GraspKit clips on TRELLIS objects: their visual GLBs on disk (graspkit_prep.py)
  aws s3 sync --quiet ${GK_PREP:-s3://xray-hands/work/m2/graspkit_trial/prep}/ $W/gkprep/ --exclude "*" --include "*/visual.glb" --include "*/meta.json"
  echo "$(ls $W/gkprep | wc -l) GraspKit objects"
fi
if [ "${GRASPS:-}" = gk ]; then  # clutter: the split's own TRELLIS objects (real size, at rest; marker for the scatter)
  aws s3 cp --quiet $SRC/index.parquet $W/gk_index.parquet
  python3 -c "
import pandas as pd, os, shutil
i = pd.read_parquet('$W/gk_index.parquet'); sp = '$SPLIT'
for u in sorted(set(i.loc[i.split == sp, 'uid'])):
    f = '$W/gkprep/%s/visual.glb' % u
    if os.path.exists(f):
        shutil.copy(f, '$W/clutter/%s/%s.glb' % (sp, u))
"
  touch $W/clutter/$SPLIT/metric_zup
else
aws s3 cp --quiet s3://xray-hands/work/m2/objv_filter/scores.parquet $W/scores.parquet  # clutter: ForeHOI pool
python3 - <<'PY'
import gzip, json, os, urllib.request
import pandas as pd
s = pd.read_parquet("/workspace/scores.parquet"); sp = os.environ.get("SPLIT", "train")
k = s[s.keep & (s.split == sp)].sample(frac=1, random_state=1).uid.tolist()[:int(os.environ.get("NCLUTTER", 300))]
B = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
paths = json.loads(gzip.decompress(urllib.request.urlopen(f"{B}/object-paths.json.gz").read()))
open("/workspace/clutter_urls.txt", "w").write("".join(f"{B}/{paths[u]} {u}\n" for u in k if u in paths))
PY
xargs -P 24 -L 1 bash -c 'curl -sfL --retry 4 -o $0/$2.glb "$1" || rm -f $0/$2.glb' $W/clutter/$SPLIT < $W/clutter_urls.txt || true
fi
echo "$(ls $W/clutter/$SPLIT | wc -l) clutter GLBs"
$BL -b --python-expr "import bpy; p=bpy.context.preferences.addons['cycles'].preferences; p.refresh_devices(); \
print('DEVICES', [(d.name, d.type) for d in p.devices])" 2>&1 | grep DEVICES
B="--hdri $W/hdri --mano-dir $D/mano/mano_v1_2/models --renderer infinigen --blender $BL --device GPU \
  --hand-tex $W/hand_tex --uv-dir $W/hand_tex --glb-dir $W/glb --rooms $W/rooms --clutter-dir $W/clutter ${KEEP:+--keep $KEEP} ${GRASPS:+--grasps $GRASPS} --gk-prep $W/gkprep ${SRC:+--src $SRC}"
# warm-up: one clip, one worker, to a local dir (OptiX / denoiser kernels compiled once before WORKERS Blenders start)
python3 scripts/m2/synth_scene_build.py --out $W/warm --workers 1 --limit 1 --refs 1 --split $SPLIT --samples 16 $B \
  2>&1 | tail -3
python3 scripts/m2/synth_scene_build.py --out ${DEST:-s3://xray-hands/train/m2_scene_ig1} --part ${PART:-0/1} \
  --split $SPLIT --workers ${WORKERS:-6} ${LIMIT:+--limit $LIMIT} ${TAG:+--tag $TAG} --seed ${SEED:-0} \
  --samples ${SAMPLES:-64} $B ${PDUP:+--p-dup=$PDUP} ${PFAR:+--p-far=$PFAR} ${FARR:+--far-range=$FARR} ${ARGS:-}
