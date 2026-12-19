# Learned registration head (scripts/rho/train_rho.py) on one GPU pod (light bootstrap: installs torch itself).
# Pulls only the ss64 latents out of the box-crop encodings (every train_<i>.tar plus val.tar) and their crop records.
# Env: SOURCES = space-separated name|hand_encoding|obj_encoding (default: DexYCB s0, the pair_s0 encodings);
# TRAIN_ARGS (e.g. --weights, --select, --steps).
set -ex -o pipefail
W=/workspace; T=s3://xray-hands/train
SOURCES=${SOURCES:-"dexycb|$T/b0_dexycb_s0_v1/encoded_box_hand_p15|$T/b0_dexycb_s0_v1/encoded_box_obj"}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python3 -c 'import pandas, pyarrow, scipy' 2>/dev/null || pip install -q pandas pyarrow scipy numpy
HR=; OR=; HG=; OG=; NM=
for src in $SOURCES; do
  IFS='|' read -r name eh eo <<< "$src"
  for E_D in "$eh $W/$name/h" "$eo $W/$name/o"; do
    set -- $E_D
    mkdir -p $2 $2_geo
    for t in $(aws s3 ls $1/ | awk '/(train_[0-9]+|val)\.tar$/{print $4}'); do
      aws s3 cp --quiet $1/$t - | tar -x -C $2 --wildcards '*/ss_latents/*' &
    done
    for f in $(aws s3 ls $1/ | awk '/crop_geo_.*\.parquet/{print $4}'); do aws s3 cp --quiet $1/$f $2_geo/$f; done
  done
  HR=$HR${HR:+,}$W/$name/h; OR=$OR${OR:+,}$W/$name/o
  HG=$HG${HG:+,}"$W/$name/h_geo/*.parquet"; OG=$OG${OG:+,}"$W/$name/o_geo/*.parquet"; NM=$NM${NM:+,}$name
done
wait
du -sh $W/*/h $W/*/o
python3 scripts/rho/train_rho.py --hand-root "$HR" --obj-root "$OR" --hand-geo "$HG" --obj-geo "$OG" --names "$NM" \
  --out $OUT/rho ${TRAIN_ARGS:-}
