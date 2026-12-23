# Posterior registration test: K sampled stage 1 latents per pair -> population variants (build_population.py:
# re-encode control, medoid, voxel votes, hand x object pairings) -> the registration head on each variant.
# Env: SOURCES (as train_rho.sh), SEED_DIRS (space-separated "name|s3_prefix_seed0,s3_prefix_seed1,..."; each
# prefix holds val/<key>.npz), CKPT (S3 rho_head.pt), EVAL_ARGS, BUILD_ARGS (e.g. --no-pairs --vote-ks 4,8,16),
# NO_PAIRS=1 (score no pairings), EXTRA_VARIANTS (more variant names to score, e.g. vote_t50_k8).
# Out: $OUT/pop/<name>_<variant>/ (latents), $OUT/pop/<name>_shapes.parquet, $OUT/pop/<name>_votes/,
#      $OUT/eval_<variant>/val_pred.parquet for variants seed0..K-1, reenc, medoid, vote_t*, pair_i_j.
set -ex -o pipefail
W=/workspace
EVAL_ONLY=1 EVAL_CKPTS= bash scripts/rho/jobs/train_rho.sh  # installs deps, pulls the encodings to $W/<name>/{h,o}
aws s3 cp --quiet $CKPT $W/head.pt
HR=; OR=; HG=; OG=; NM=
for src in $SOURCES; do
  IFS='|' read -r name eh eo <<< "$src"
  HR=$HR${HR:+,}$W/$name/h; OR=$OR${OR:+,}$W/$name/o
  HG=$HG${HG:+,}"$W/$name/h_geo/*.parquet"; OG=$OG${OG:+,}"$W/$name/o_geo/*.parquet"; NM=$NM${NM:+,}$name
done
K=0
for sd in $SEED_DIRS; do
  IFS='|' read -r name pref <<< "$sd"
  i=0; L=""
  for p in ${pref//,/ }; do
    d=$W/pop_in/$name/seed$i; mkdir -p $d; aws s3 sync --quiet $p $d
    L=$L${L:+,}$d; i=$((i + 1))
  done
  K=$i
  python3 scripts/rho/build_population.py --name $name --gt-hand $W/$name/h --gt-obj $W/$name/o --seeds $L \
    --decoder $W/ss_dec.safetensors --encoder $W/ss_enc.safetensors --out $OUT/pop ${BUILD_ARGS:-}
done
V="reenc medoid vote_t25 vote_t50 vote_t75"
for i in $(seq 0 $((K - 1))); do
  V="$V seed$i"
  [ -n "${NO_PAIRS:-}" ] || for j in $(seq 0 $((K - 1))); do [ $i != $j ] && V="$V pair_${i}_${j}"; done
done
V="$V ${EXTRA_VARIANTS:-}"
[ -z "${VARIANTS:-}" ] || V=$VARIANTS  # VARIANTS: score exactly these
for v in $V; do
  SM=""
  for src in $SOURCES; do
    IFS='|' read -r name eh eo <<< "$src"
    d=$OUT/pop/${name}_$v; [[ $v == seed* ]] && d=$W/pop_in/$name/$v
    SM=$SM${SM:+,}$d
  done
  python3 scripts/rho/train_rho.py --hand-root "$HR" --obj-root "$OR" --hand-geo "$HG" --obj-geo "$OG" --names "$NM" \
    --sampled "$SM" --eval-only $W/head.pt --decoder $W/ss_dec.safetensors --out $OUT/eval_$v ${EVAL_ARGS:-}
done
