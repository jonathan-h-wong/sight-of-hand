# M2 synthetic set v2 (scripts/m2/synth_scene_build.py: ForeHOI scenes re-rendered at DexYCB framing) on a CPU pod
# (scripts/runpod/cpu_submit.sh). Env: PART (i/n), DEST (default s3://xray-hands/train/m2_scene_v2), WORKERS, LIMIT.
set -ex
pip install -q trimesh embreex rtree scipy libigl pillow opencv-python-headless pygltflib
D=/workspace/data; mkdir -p $D/mano /workspace/hdri
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $D/mano/ && (cd $D/mano && python3 -m zipfile -e mano_v1_2.zip .)
git clone -q --depth 1 https://github.com/jonathan-h-wong/sight-of-hand-eval /workspace/eval
export PYTHONPATH=$PWD:/workspace/eval
# HDRIs: every Poly Haven indoor panorama we hold, plus 100 others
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
python3 scripts/m2/synth_scene_build.py --out ${DEST:-s3://xray-hands/train/m2_scene_v2} --part ${PART:-0/1} \
  --hdri /workspace/hdri --workers ${WORKERS:-$(( $(nproc) - 2 ))} --mano-dir $D/mano/mano_v1_2/models ${LIMIT:+--limit $LIMIT} ${SPLIT:+--split $SPLIT} ${TAG:+--tag $TAG} --seed ${SEED:-0} ${ARGS:-}
