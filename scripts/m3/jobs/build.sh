# M3 real-data build on a RunPod CPU pod (scripts/runpod/cpu_submit.sh): DS = ho3d | arctic | hoi4d.
# Writes s3://xray-hands/train/m3_<DS>_v1/{shards/, parts/, index.parquet, p0_summary.json}. Env: BUILD_ARGS.
set -ex
R=/workspace; D=$R/data; mkdir -p $D/mano
{ apt-get -qq update && apt-get -qq install -y unzip git libgl1 libglib2.0-0; } > /dev/null 2>&1 || true
pip install -q numpy pandas pyarrow pillow pyyaml boto3 trimesh embreex scipy libigl av opencv-python-headless
[ -d $R/eval ] || git clone -q --depth 1 https://github.com/jonathan-h-wong/sight-of-hand-eval $R/eval
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $D/mano/ && unzip -q -o $D/mano/mano_v1_2.zip -d $D/mano
case $DS in
  ho3d)
    mkdir -p $D/dexycb && aws s3 cp --quiet s3://xray-hands/raw/dexycb/models.tar.gz - | tar -xzf - -C $D/dexycb --wildcards '*textured_simple.obj' ;;
  arctic)
    mkdir -p $D/arctic
    for k in raw_seqs.zip meta.zip; do aws s3 cp --quiet s3://xray-hands/raw/arctic/data/$k $D/arctic/ && unzip -q -o $D/arctic/$k -d $D/arctic && rm $D/arctic/$k; done ;;
esac
W=${WORKERS:-$(nproc)}
PYTHONPATH=$PWD:$R/eval python3 scripts/m3/build_$DS.py --data $D --out-prefix train/m3_${DS}_v1 --workers $W \
  --work $R/work ${BUILD_ARGS:-} 2>&1 | tee $OUT/build_$DS.log
aws s3 cp --quiet s3://xray-hands/train/m3_${DS}_v1/p0_summary.json $OUT/p0_summary_$DS.json || true
