# Infinigen twins of the DexYCB box-test frames + the Objaverse pool quality filter (eval only, nothing trains),
# on a light GPU pod with many vCPUs (scripts/runpod/light_gpu_bootstrap.sh):
#   (F) Objaverse filter  every M2 pool uid (m2_forehoi_v1, train + val): GLB thumbnails (objv_thumbs.py, Blender
#                         Cycles) + CLIP / mesh / metadata scores (objv_filter.py) -> s3://.../objv_filter/
#   (R) rooms             Infinigen 2.0 (pip infinigen==1.27.0, BSD-3) single rooms, scene only (no own render)
#   (T) twins             each box-test frame's hand + YCB object + synthetic arm on a free tabletop of a room, with
#                         the frame's own camera (infinigen_twin.py), filtered train-pool Objaverse clutter around it;
#                         camera noise / blur + JPEG (as the other twins); ig_cam = camera-statistics matched
#   (E) INSID3 box test + every head (real / embree_v2 / embree_v3) on twin_ig, twin_ig_cam, and twin_hdri for
#       reference; real DexYCB is always in the eval.
# Stages checkpoint to s3://xray-hands/work/m2/{objv_filter,infinigen/twins}/ so a rerun resumes.
# Env: LIT=1 (overhead light + exposure matched to each real frame; with a new IGV), NROOMS (24), PAR_ROOMS (vCPU / 4), PAR_RENDER (Blenders sharing the GPU, 6), SAMPLES (64), LIMIT (keys),
#      THR (CLIP p_good threshold, 0.5), NCLUTTER (GLBs in the clutter dir, 400).
set -ex
W=/workspace; J=s3://xray-hands/work/b0/jobs; S=$W/s
F=s3://xray-hands/work/m2/objv_filter; P=s3://xray-hands/work/m2/infinigen/twins
have() { aws s3 ls $1 > /dev/null 2>&1; }
for i in 1 2 3; do  # retried on other mirrors: archive.ubuntu.com served corrupt files (hash sum mismatch)
  apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 \
    libsm6 libice6 libegl1 xz-utils libglib2.0-0 libgomp1 > /dev/null && break
  apt-get clean; rm -rf /var/lib/apt/lists/*; sleep 20; [ $i = 3 ] && exit 1
  m=$([ $i = 1 ] && echo http://mirrors.edge.kernel.org/ubuntu || echo http://mirror.math.princeton.edu/pub/ubuntu)
  sed -i -E "s#http://[a-z.]*(archive|security)\.ubuntu\.com/ubuntu/?#$m/#g; s#http://mirrors\.edge\.kernel\.org/ubuntu/#$m/#g" \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.list 2>/dev/null || true
done
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q trimesh embreex rtree scipy libigl pillow opencv-python-headless pygltflib pandas pyarrow boto3 pyyaml \
  einops scikit-learn pycocotools torchmetrics termcolor matplotlib transformers==4.57.3 uv
BV=4.2.23; curl -sL https://download.blender.org/release/Blender4.2/blender-$BV-linux-x64.tar.xz | tar -xJ -C $W
BL=$W/blender-$BV-linux-x64/blender
NCPU=$(nproc); echo "vCPU $NCPU"; nvidia-smi --query-gpu=name,memory.total --format=csv

# ---------------- (R) rooms, on the CPUs, in the background while (F) uses the GPU and the network
rooms() {
  if have $P/rooms.tar; then aws s3 cp --quiet $P/rooms.tar - | tar -xf - -C $W; return; fi
  uv venv -q --python 3.11 $W/igv && VIRTUAL_ENV=$W/igv uv pip install -q infinigen==1.27.0
  local n=${NROOMS:-24} i kinds=(room_kitchen_rand room_diningroom_rand room_kitchen_rand room_diningroom_rand
    room_livingroom_rand room_kitchen_rand room_diningroom_rand room_rand)
  for ((i = 0; i < n; i++)); do echo "$i ${kinds[$((i % 8))]}"; done > $W/rooms.txt
  mkdir -p $W/rooms
  xargs -P ${PAR_ROOMS:-$((NCPU / 4))} -L 1 bash -c 'd=$0/rooms/$(printf %02d $1)_$2; t0=$(date +%s);
    timeout 1800 $0/igv/bin/infinigen $2 --seed $((1000 + $1)) --output $d --save_blend --cpu_threads 4 > $d.log 2>&1;
    echo "$(basename $d) rc $? $(( $(date +%s) - t0 ))s" >> $0/room_times.txt' $W < $W/rooms.txt || true
  cat $W/room_times.txt
  (cd $W && tar -cf - rooms/*/scene.blend room_times.txt) | aws s3 cp --quiet - $P/rooms.tar
}
rooms > $W/rooms.log 2>&1 &
ROOMS_PID=$!

# ---------------- (F) Objaverse pool filter
mkdir -p $S/objv $W/glb
aws s3 cp --quiet s3://xray-hands/train/m2_forehoi_v1/index.parquet $S/fh_index.parquet
python3 - <<'PY'
import gzip, json, urllib.request
import pandas as pd
ix = pd.read_parquet("/workspace/s/fh_index.parquet")
pool = ix[ix.split.isin(["train", "val"])][["uid", "split"]].drop_duplicates("uid")  # no GraspXL test objects
pool.to_parquet("/workspace/s/objv/pool.parquet")
B = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
paths = json.loads(gzip.decompress(urllib.request.urlopen(f"{B}/object-paths.json.gz").read()))
open("/workspace/s/objv/urls.txt", "w").write("".join(f"{B}/{paths[u]} {u}\n" for u in pool.uid if u in paths))
open("/workspace/s/objv/meta.txt", "w").write("".join(sorted({f"{B}/metadata/{paths[u].split('/')[1]}.json.gz\n"
                                                              for u in pool.uid if u in paths})))
print(len(pool), "pool uids")
PY
dl() { xargs -P 24 -L 1 bash -c 'if [ ! -s $1/$3.glb ]; then curl -sfL --retry 4 -o $1/$3.glb.tmp "$2" && mv $1/$3.glb.tmp $1/$3.glb; fi' x $W/glb; }
if have $F/scores.parquet; then
  aws s3 cp --quiet $F/scores.parquet $S/objv/
else
  dl < $S/objv/urls.txt || true
  echo "$(ls $W/glb | grep -c '\.glb$') GLBs"
  mkdir -p $S/objv/meta && (cd $S/objv/meta && xargs -P 16 -n 1 curl -sfLO --retry 4 < ../meta.txt) || true
  ls $W/glb | grep '\.glb$' | sed 's/\.glb$//' > $S/objv/have.txt
  NT=${PAR_THUMBS:-4}; split -n l/$NT -d $S/objv/have.txt $S/objv/part_
  for f in $S/objv/part_*; do
    $BL -b -noaudio -t 4 -P scripts/m2/objv_thumbs.py -- --glbs $W/glb --list $f --out $W/thumbs/$(basename $f) \
      --device GPU > $f.log 2>&1 &
  done
  wait $(jobs -p | grep -v "^$ROOMS_PID$") || true
  mkdir -p $W/thumbs/all && for d in $W/thumbs/part_*; do find $d -name '*.jpg' -exec mv -t $W/thumbs/all/ {} +
    cat $d/stats.jsonl >> $W/thumbs/all/stats.jsonl; done
  mkdir -p $OUT/objv_filter
  python3 scripts/m2/objv_filter.py --thumbs $W/thumbs/all --meta-dir $S/objv/meta --uids $S/objv/pool.parquet \
    --out $OUT/objv_filter --thr ${THR:-0.5} 2>&1 | grep -v Warning | tee $OUT/objv_filter/filter.txt
  aws s3 cp --quiet $OUT/objv_filter/scores.parquet $F/scores.parquet
  aws s3 sync --quiet $OUT/objv_filter/ $F/ --exclude scores.parquet
  (cd $W/thumbs/all && tar -cf - .) | aws s3 cp --quiet - $F/thumbs.tar
  cp $OUT/objv_filter/scores.parquet $S/objv/
fi
# clutter: a random sample of the kept train-pool GLBs
mkdir -p $W/clutter
python3 - <<'PY'
import os, pandas as pd
s = pd.read_parquet("/workspace/s/objv/scores.parquet")
k = s[s.keep & (s.split == "train")].sample(frac=1, random_state=0).uid.tolist()[:int(os.environ.get("NCLUTTER", 400))]
urls = dict(l.split()[::-1] for l in open("/workspace/s/objv/urls.txt"))
open("/workspace/s/clutter_urls.txt", "w").write("".join(f"{urls[u]} {u}\n" for u in k if u in urls))
PY
dl < $S/clutter_urls.txt || true
for u in $(awk '{print $2}' $S/clutter_urls.txt); do [ -s $W/glb/$u.glb ] && ln -sf $W/glb/$u.glb $W/clutter/$u.glb; done
echo "$(ls $W/clutter | wc -l) clutter GLBs"

# ---------------- DexYCB box-test data, twin specs (domain_gap_probes.sh, on branch claude/m2-embree-archive)
mkdir -p $S/mano $S/hand_tex $S/data $S/ycb $S/npz $S/ck $S/hdri
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $S/mano/ && (cd $S/mano && python3 -m zipfile -e mano_v1_2.zip .)
aws s3 sync --quiet s3://xray-hands/work/m2/hand_tex_v2/ $S/hand_tex/
aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $S/data
aws s3 cp --quiet s3://xray-hands/raw/dexycb/calibration.tar.gz - | tar -xzf - -C $S
aws s3 cp --quiet s3://xray-hands/raw/dexycb/models.tar.gz - | tar -xzf - -C $S/ycb --wildcards '*textured_simple.obj*' '*texture_map.png'
python3 - <<'PY'
import io, tarfile, boto3, pandas as pd
s3 = boto3.client("s3"); B = "xray-hands"
q = set(pd.read_parquet("/workspace/s/data/queries.parquet").key)
ks = [o["Key"] for o in s3.list_objects_v2(Bucket=B, Prefix="train/b0_dexycb_s0_v1/parts/index_")["Contents"]]
ix = pd.concat([pd.read_parquet(io.BytesIO(s3.get_object(Bucket=B, Key=k)["Body"].read())) for k in ks])
ix = ix[ix.key.isin(q)]
for sh in ix.shard.unique():
    with tarfile.open(fileobj=s3.get_object(Bucket=B, Key=f"train/b0_dexycb_s0_v1/shards/{sh}")["Body"], mode="r|") as tf:
        for m in tf:
            if m.name.endswith(".npz") and m.name[:-4] in q:
                open(f"/workspace/s/npz/{m.name}", "wb").write(tf.extractfile(m).read())
print(len(ix), "query samples")
PY
(cd scripts/m2 && python3 twin_dexycb.py --data $S/data --npz $S/npz --ycb $S/ycb/models --calib $S/calibration \
  --mano-dir $S/mano/mano_v1_2/models --hdri $S/hdri --hand-tex $S/hand_tex --uv-dir $S/hand_tex --blender $BL \
  --out $W/spec --ig-specs --workers 8 ${LIMIT:+--limit $LIMIT}) 2>&1 | tail -3
wait $ROOMS_PID || true; cat $W/rooms.log | tail -30
ls $W/rooms/*/scene.blend | wc -l

# ---------------- (T) twins in the rooms: 3 passes, a key whose room has no placement for it moves on to another room
TW=$W/tw; mkdir -p $TW/ig_png $TW/ig/queries
IGV=${IGV:-ig_png}  # checkpoint name of the renders: a new name re-renders (e.g. IGV=ig_png_lit LIT=1)
if have $P/$IGV.tar; then aws s3 cp --quiet $P/$IGV.tar - | tar -xf - -C $TW; else
ls $W/rooms/*/scene.blend > $W/blends.txt
for pass in 0 1 2; do
  python3 - $pass <<'PY'
import sys, zlib, json, glob
from pathlib import Path
p = int(sys.argv[1]); W = Path("/workspace")
blends = [l.strip() for l in open(W / "blends.txt") if l.strip()]
done = {Path(f).stem for f in glob.glob(str(W / "tw/ig_png/*.png"))}
keys = [Path(f).stem for f in glob.glob(str(W / "spec/ig_specs/*.npz"))]
todo = {}
for k in keys:
    if k not in done:
        todo.setdefault(blends[(zlib.crc32(k.encode()) + p * 7) % len(blends)], []).append(k)
(W / "assign").mkdir(exist_ok=True)
for f in glob.glob(str(W / "assign/*")):
    Path(f).unlink()
with open(W / "assign.txt", "w") as fo:
    for i, (b, ks) in enumerate(sorted(todo.items())):
        (W / f"assign/{i:02d}.txt").write_text("\n".join(ks) + "\n")
        fo.write(f"{b} {W}/assign/{i:02d}.txt\n")
print(f"pass {p}: {sum(map(len, todo.values()))} keys over {len(todo)} rooms")
PY
  [ -s $W/assign.txt ] || break
  xargs -P ${PAR_RENDER:-6} -L 1 bash -c '$0 -b $1 -P scripts/m2/infinigen_twin.py -- --specs /workspace/spec/ig_specs \
    --keys $2 --out /workspace/tw/ig_png --clutter /workspace/clutter --samples '"${SAMPLES:-64}"' --device GPU \
    --seed '"$pass"' '"${LIT:+--real /workspace/s/data/queries}"' 2>&1 | grep -a "spots\|tries\|placement\|Error\|rror:" >> /workspace/tw/render.log' $BL < $W/assign.txt || true
  echo "after pass $pass: $(ls $TW/ig_png/*.png | wc -l) twins"
done
cat $TW/ig_png/*_placements.jsonl > $OUT/placements.jsonl; cp $TW/render.log $OUT/
(cd $TW && tar -cf - ig_png) | aws s3 cp --quiet - $P/$IGV.tar; fi
# camera noise / blur + JPEG as twin_dexycb.py does for its twins
python3 - <<'PY'
import glob, zlib
from pathlib import Path
import numpy as np
from PIL import Image
import sys; sys.path.insert(0, "scripts/m2")
import scene_render as SR
for f in glob.glob("/workspace/tw/ig_png/*.png"):
    k = Path(f).stem
    rng = np.random.default_rng(zlib.crc32(k.encode()) + 17)
    im = SR.degrade(np.asarray(Image.open(f).convert("RGB")).astype(np.float32), rng)
    Image.fromarray(im).save(f"/workspace/tw/ig/queries/{k}.jpg", quality=int(rng.integers(80, 96)))
PY
python3 scripts/m2/camera_match.py fit --real $S/data/refs --out $OUT/dexycb_cam.parquet
python3 scripts/m2/camera_match.py apply --stats $OUT/dexycb_cam.parquet --src $TW/ig/queries --dst $TW/ig_cam/queries
aws s3 cp --quiet s3://xray-hands/work/m2/gap_probes/tw.tar - | tar -xf - -C $W tw/hdri
for m in ig ig_cam hdri; do  # box-test layout: real refs, GT masks of the real frames, the keys rendered here
  cp -r $S/data/refs $S/data/refs.parquet $TW/$m/ && cp $S/data/queries/*.png $TW/$m/queries/
  python3 - "$TW/$m" <<'PY'
import sys, glob, pandas as pd
from pathlib import Path
d = Path(sys.argv[1]); q = pd.read_parquet("/workspace/s/data/queries.parquet")
ig = {Path(f).stem for f in glob.glob("/workspace/tw/ig/queries/*.jpg")}
q[[(d / "queries" / f"{k}.jpg").exists() and k in ig for k in q.key]].to_parquet(d / "queries.parquet")
print(d.name, len(pd.read_parquet(d / "queries.parquet")), "queries")
PY
done
mkdir -p $OUT/samples && ls $TW/ig/queries/*.jpg | shuf -n 24 --random-source=<(yes) | xargs -I{} cp {} $OUT/samples/

# ---------------- (E) INSID3 + heads
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
for m in ig ig_cam hdri; do
  python3 scripts/insid3/box_test.py --data $TW/$m --insid3 $W/insid3 --dinov3 $W/dinov3 --weights $WF --shots 5 \
    --image-size 1024 --n-vis 0 --out $W/bt_$m 2> >(grep -v '%' >&2)
  cp $W/bt_$m/rows.parquet $OUT/insid3_rows_$m.parquet || true
done
aws s3 sync --quiet $J/insid3_box_v1/out/s1024/masks $W/insid3_masks
for h in prompted_amodal_v2 m2v2_prompted m2v3_prompted; do aws s3 cp --quiet $J/$h/out/run/ckpt.pt $S/ck/$h.pt; done
VS=""; for m in ig ig_cam hdri; do VS="$VS,twin_$m=$TW/$m:$W/bt_$m/masks"; done
python3 scripts/insid3/train_prompted.py --out $OUT --val-data $S/data --insid3-masks $W/insid3_masks \
  --val-sets ${VS#,} \
  --eval-only real=$S/ck/prompted_amodal_v2.pt,embree_v2=$S/ck/m2v2_prompted.pt,embree_v3=$S/ck/m2v3_prompted.pt \
  2>&1 | tee $OUT/eval.txt
