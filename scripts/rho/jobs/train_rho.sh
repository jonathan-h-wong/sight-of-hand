# Learned registration head (scripts/rho/train_rho.py) on one GPU pod (light bootstrap is enough: torch only).
# Pulls only the ss64 latents out of the box-crop encodings (EH, EO: train_<i>.tar for i < NSHARDS, val.tar) and their
# crop records. Env: EH, EO, NSHARDS (3), TRAIN_ARGS. Default data: DexYCB s0 (the pair_s0 encodings).
set -ex -o pipefail
W=/workspace; T=s3://xray-hands/train/b0_dexycb_s0_v1
EH=${EH:-$T/encoded_box_hand_p15}; EO=${EO:-$T/encoded_box_obj}; N=${NSHARDS:-3}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python3 -c 'import pandas, pyarrow, scipy' 2>/dev/null || pip install -q pandas pyarrow scipy numpy
mkdir -p $W/ch $W/co $W/geo_h $W/geo_o
for E_D in "$EH $W/ch $W/geo_h" "$EO $W/co $W/geo_o"; do
  set -- $E_D
  for t in $(seq -f "train_%g" 0 $((N - 1))) val; do
    aws s3 cp --quiet $1/$t.tar - | tar -x -C $2 --wildcards '*/ss_latents/*' &
  done
  for f in $(aws s3 ls $1/ | awk '/crop_geo_.*\.parquet/{print $4}'); do aws s3 cp --quiet $1/$f $3/$f; done
done
wait
du -sh $W/ch $W/co
python3 scripts/rho/train_rho.py --hand-root $W/ch --obj-root $W/co --hand-geo "$W/geo_h/*.parquet" \
  --obj-geo "$W/geo_o/*.parquet" --out $OUT/rho ${TRAIN_ARGS:-}
