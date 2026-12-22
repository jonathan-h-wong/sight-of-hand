# Learned registration head (scripts/rho/train_rho.py) on one GPU pod (light bootstrap: installs torch itself).
# Pulls only the ss64 latents out of the box-crop encodings (every train_<i>.tar plus val.tar) and their crop records.
# Env: SOURCES = space-separated name|hand_encoding|obj_encoding (default: DexYCB s0, the pair_s0 encodings);
# TRAIN_ARGS (e.g. --weights, --select, --steps). SAMPLED: space-separated name|s3_prefix of sample_latents.py
# outputs (<prefix>/<split>/<key>.npz), passed as --sampled in source order. EVAL_CKPTS: space-separated S3 rho_head.pt
# to score on every val source (train_rho --eval-only) before training, out $OUT/eval_<i>.json. IMAGES=1: also extract
# the conditioning crop images (needed by --arch v3).
set -ex -o pipefail
W=/workspace; T=s3://xray-hands/train
SOURCES=${SOURCES:-"dexycb|$T/b0_dexycb_s0_v1/encoded_box_hand_p15|$T/b0_dexycb_s0_v1/encoded_box_obj"}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python3 -c 'import pandas, pyarrow, scipy, PIL, safetensors' 2>/dev/null || pip install -q pandas pyarrow scipy numpy pillow safetensors
[ -z "${IMAGES:-}" ] || python3 -c 'import transformers as t; assert t.__version__ == "4.57.3"' 2>/dev/null || pip install -q transformers==4.57.3
HR=; OR=; HG=; OG=; NM=
for src in $SOURCES; do
  IFS='|' read -r name eh eo <<< "$src"
  for E_D in "$eh $W/$name/h" "$eo $W/$name/o"; do
    set -- $E_D
    mkdir -p $2 $2_geo
    for t in $(aws s3 ls $1/ | awk '/(train_[0-9]+|val)\.tar$/{print $4}'); do
      if [ -n "${IMAGES:-}" ]; then  # v3 reads the conditioning crops (renders_cond view00.png + transforms.json)
        (aws s3 cp --quiet $1/$t - | tar -x -C $2 --wildcards '*/ss_latents/*' '*/renders_cond/*'; echo "got $1/$t") &
      else
        (aws s3 cp --quiet $1/$t - | tar -x -C $2 --wildcards '*/ss_latents/*'; echo "got $1/$t") &
      fi
    done
    for f in $(aws s3 ls $1/ | awk '/crop_geo_.*\.parquet/{print $4}'); do aws s3 cp --quiet $1/$f $2_geo/$f; done
  done
  HR=$HR${HR:+,}$W/$name/h; OR=$OR${OR:+,}$W/$name/o
  HG=$HG${HG:+,}"$W/$name/h_geo/*.parquet"; OG=$OG${OG:+,}"$W/$name/o_geo/*.parquet"; NM=$NM${NM:+,}$name
done
SM=
for src in $SOURCES; do
  IFS='|' read -r name eh eo <<< "$src"; d=""
  for sp in ${SAMPLED:-}; do
    IFS='|' read -r sn sp3 <<< "$sp"
    if [ "$sn" = "$name" ]; then d=$W/samp/$name; mkdir -p $d; aws s3 sync --quiet $sp3 $d & fi
  done
  SM=$SM,$d
done
SM=${SM#,}
wait
du -sh $W/*/h $W/*/o; [ -d $W/samp ] && du -sh $W/samp/*
SA=""; [ -n "${SAMPLED:-}" ] && SA="--sampled $SM"
i=0
for ck in ${EVAL_CKPTS:-}; do
  aws s3 cp --quiet $ck $W/eval_$i.pt
  python3 scripts/rho/train_rho.py --hand-root "$HR" --obj-root "$OR" --hand-geo "$HG" --obj-geo "$OG" --names "$NM" \
    $SA --eval-only $W/eval_$i.pt --out $OUT/eval_$i ${EVAL_ARGS:-}
  i=$((i + 1))
done
[ -n "${INIT_CKPT:-}" ] && aws s3 cp --quiet $INIT_CKPT $W/init.pt  # warm start: pass --init-from /workspace/init.pt
[ -n "${EVAL_ONLY:-}" ] && exit 0  # EVAL_ONLY=1: only the EVAL_CKPTS scoring
if [ -n "${POINTS_S3:-}" ]; then  # v5: decoded surface points, cached on S3 across jobs
  aws s3 sync --quiet $POINTS_S3 $W/pts_cache || true
  python3 scripts/rho/train_rho.py --hand-root "$HR" --obj-root "$OR" --hand-geo "$HG" --obj-geo "$OG" --names "$NM" \
    $SA --out $OUT/rho ${TRAIN_ARGS:-} --points-cache $W/pts_cache --decode-only
  aws s3 sync --quiet $W/pts_cache $POINTS_S3
fi
python3 scripts/rho/train_rho.py --hand-root "$HR" --obj-root "$OR" --hand-geo "$HG" --obj-geo "$OG" --names "$NM" \
  $SA --out $OUT/rho ${TRAIN_ARGS:-} ${POINTS_S3:+--points-cache $W/pts_cache}
