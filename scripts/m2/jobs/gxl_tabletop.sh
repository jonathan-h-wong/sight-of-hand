# ig2 grasp source: contact-audited GraspXL tabletop grasps (gxl_tabletop.py) + the Objaverse quality filter
# (objv_thumbs.py + objv_filter.py, as for the ForeHOI pool) on the objects that pass, on a light GPU pod with many
# vCPUs (the audit is CPU; thumbnails + CLIP use the GPU).
#   -> s3://xray-hands/train/m2_gxltab_v1/{index,clips}.parquet, s3://xray-hands/work/m2/objv_filter_gxltab/
# Env: NTRAIN (12000 objects audited), NVAL (800), THR (CLIP p_good, 0.5), PAR_THUMBS (4).
set -ex
W=/workspace; S=$W/s; G=s3://xray-hands/train/m2_gxltab_v1; F=s3://xray-hands/work/m2/objv_filter_gxltab
have() { aws s3 ls $1 > /dev/null 2>&1; }
for i in 1 2 3; do
  apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 \
    libsm6 libice6 libegl1 xz-utils libglib2.0-0 libgomp1 > /dev/null && break
  apt-get clean; rm -rf /var/lib/apt/lists/*; sleep 20; [ $i = 3 ] && exit 1
  m=$([ $i = 1 ] && echo http://mirrors.edge.kernel.org/ubuntu || echo http://mirror.math.princeton.edu/pub/ubuntu)
  sed -i -E "s#http://[a-z.]*(archive|security)\.ubuntu\.com/ubuntu/?#$m/#g; s#http://mirrors\.edge\.kernel\.org/ubuntu/#$m/#g" \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.list 2>/dev/null || true
done
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q trimesh embreex rtree scipy libigl pillow opencv-python-headless pygltflib pandas pyarrow boto3 \
  transformers==4.57.3
BV=4.2.23; curl -sL https://download.blender.org/release/Blender4.2/blender-$BV-linux-x64.tar.xz | tar -xJ -C $W
BL=$W/blender-$BV-linux-x64/blender
mkdir -p $S/mano $S/objv $W/glb $W/data/mano
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $W/data/mano/ && (cd $W/data/mano && python3 -m zipfile -e mano_v1_2.zip .)
git clone -q --depth 1 https://github.com/jonathan-h-wong/sight-of-hand-eval $W/eval
export PYTHONPATH=$PWD:$W/eval
NCPU=$(nproc); echo "vCPU $NCPU"

# ---------------- audit
if ! have $G/index.parquet; then
  (cd scripts/m2 && python3 gxl_tabletop.py --out $G --n-train ${NTRAIN:-12000} --n-val ${NVAL:-800} \
    --workers $((NCPU - 2)) --mano-dir $W/data/mano/mano_v1_2/models) 2>&1 | grep -v Warning | tee $OUT/audit.txt
fi
aws s3 cp --quiet $G/index.parquet $S/gt_index.parquet

# ---------------- Objaverse filter on the passing objects
if ! have $F/scores.parquet; then
  python3 - <<'PY'
import gzip, json, urllib.request
import pandas as pd
ix = pd.read_parquet("/workspace/s/gt_index.parquet")
pool = ix[["uid", "split"]].drop_duplicates("uid")
pool.to_parquet("/workspace/s/objv/pool.parquet")
B = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
paths = json.loads(gzip.decompress(urllib.request.urlopen(f"{B}/object-paths.json.gz").read()))
open("/workspace/s/objv/urls.txt", "w").write("".join(f"{B}/{paths[u]} {u}\n" for u in pool.uid if u in paths))
open("/workspace/s/objv/meta.txt", "w").write("".join(sorted({f"{B}/metadata/{paths[u].split('/')[1]}.json.gz\n"
                                                              for u in pool.uid if u in paths})))
print(len(pool), "objects passed the audit")
PY
  xargs -P 24 -L 1 bash -c 'curl -sfL --retry 4 -o $0/$2.glb.tmp "$1" && mv $0/$2.glb.tmp $0/$2.glb' $W/glb < $S/objv/urls.txt || true
  echo "$(ls $W/glb | grep -c '\.glb$') GLBs"
  mkdir -p $S/objv/meta && (cd $S/objv/meta && xargs -P 16 -n 1 curl -sfLO --retry 4 < ../meta.txt) || true
  ls $W/glb | grep '\.glb$' | sed 's/\.glb$//' > $S/objv/have.txt
  NT=${PAR_THUMBS:-4}; split -n l/$NT -d $S/objv/have.txt $S/objv/part_
  for f in $S/objv/part_*; do
    $BL -b -noaudio -t 4 -P scripts/m2/objv_thumbs.py -- --glbs $W/glb --list $f --out $W/thumbs/$(basename $f) \
      --device GPU > $f.log 2>&1 &
  done
  wait || true
  mkdir -p $W/thumbs/all && for d in $W/thumbs/part_*; do find $d -name '*.jpg' -exec mv -t $W/thumbs/all/ {} +
    cat $d/stats.jsonl >> $W/thumbs/all/stats.jsonl; done
  mkdir -p $OUT/objv_filter
  python3 scripts/m2/objv_filter.py --thumbs $W/thumbs/all --meta-dir $S/objv/meta --uids $S/objv/pool.parquet \
    --out $OUT/objv_filter --thr ${THR:-0.5} 2>&1 | grep -v Warning | tee $OUT/objv_filter/filter.txt
  aws s3 cp --quiet $OUT/objv_filter/scores.parquet $F/scores.parquet
  aws s3 sync --quiet $OUT/objv_filter/ $F/ --exclude scores.parquet
fi
aws s3 cp --quiet $F/scores.parquet $S/scores.parquet
python3 - <<'PY'
import pandas as pd
ix = pd.read_parquet("/workspace/s/gt_index.parquet"); s = pd.read_parquet("/workspace/s/scores.parquet")
k = set(s[s.keep].uid); kx = ix[ix.uid.isin(k)]
print("audit-passed clips", ix.groupby("split")["clip"].nunique().to_dict(), "frames", ix.groupby("split").size().to_dict())
print("+ objv filter      ", kx.groupby("split")["clip"].nunique().to_dict(), "frames", kx.groupby("split").size().to_dict())
PY
