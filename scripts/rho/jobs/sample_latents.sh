# Sampled stage 1 latents (scripts/rho/sample_latents.py) for the learned-registration head, on an H100 pod.
# Env: PAIR (S3 paired checkpoint), SOURCES (space-separated "name|hand_enc|obj_enc" S3 prefixes, as train_rho.sh),
#   TRAIN_SHARD (train_<i>.tar to take train pairs from, default 0), TRAIN_LIMIT (train pairs per source, default
#   2500; 0 = all in the shard), SPLITS (default "val train"), ARGS (extra sample_latents.py flags),
#   RENDERS (S3 prefix of prebuilt <name>_<h|o>.tar with only the needed renders_cond; skips the big shards),
#   SEEDS (space-separated; each to $OUT/<name>_seed<s>), KEYS (S3 prefix with <name>.txt key lists).
# Out: $OUT/<name>/<split>/<key>.npz (synced to S3 as the job runs).
set -ex
W=/workspace; mkdir -p $W
aws s3 cp --quiet $PAIR $W/pair.pt
for src in $SOURCES; do
  IFS='|' read -r name he oe <<< "$src"
  for part in h o; do
    enc=$he; [ $part = o ] && enc=$oe
    mkdir -p $W/$name/$part
    if [ -n "${RENDERS:-}" ]; then  # prebuilt small tar of just the needed renders_cond: $RENDERS/<name>_<part>.tar
      aws s3 cp --quiet $RENDERS/${name}_$part.tar - | tar -xf - -C $W/$name/$part; continue
    fi
    TS="val train_${TRAIN_SHARD:-0}"; [ "${SPLITS:-val train}" = val ] && TS=val
    for t in $TS; do
      # a streamed download has hung for hours on some pods: time-limit it and retry
      for try in 1 2 3; do
        timeout 2400 bash -c "aws s3 cp --quiet $enc/$t.tar - | tar -xf - -C $W/$name/$part --wildcards '*/renders_cond/*'" \
          && break || echo "download $enc/$t.tar failed or timed out (try $try)"
      done
    done
  done
done
cd $PX
for src in $SOURCES; do
  IFS='|' read -r name he oe <<< "$src"
  KA=""; if [ -n "${KEYS:-}" ]; then aws s3 cp --quiet $KEYS/$name.txt $W/keys_$name.txt; KA="--keys $W/keys_$name.txt"; fi
  for seed in ${SEEDS:-0}; do
    o=$OUT/$name; [ -n "${SEEDS:-}" ] && o=$OUT/${name}_seed$seed
    for split in ${SPLITS:-val train}; do
      L=0; [ $split = train ] && L=${TRAIN_LIMIT:-2500}
      python3 /root/code/scripts/rho/sample_latents.py --hand-root $W/$name/h --obj-root $W/$name/o --split $split \
        --pair $W/pair.pt --limit $L --out $o --seed $seed $KA ${ARGS:-}
    done
  done
done
