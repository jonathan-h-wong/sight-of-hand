# Encode val (with P1 round trip + P2 overlays), then train; each split is tarred to
# s3://xray-hands/train/b0_dexycb_s0_v1/encoded/<split>.tar as soon as it is done. Run by b0_gpu_bootstrap.sh.
# C1 crops: CROP=hand|obj writes to .../encoded_crop_<part>/ (ENC overrides the destination).
# CROP_GEO=<S3 prefix>: per-split crop records obj_geo_<split>.parquet there (joint flow box crops, encode_b0 --crop-geo).
set -ex
if [ -n "${CROP:-}" ]; then E=${ENC:-s3://xray-hands/train/b0_dexycb_s0_v1/encoded_crop_$CROP}; CA="--crop $CROP ${CROP_ARGS:-}"; SKIP_P5=1
else E=${ENC:-s3://xray-hands/train/b0_dexycb_s0_v1/encoded}; CA=""; fi
cd $PX
nvidia-smi
[ -z "${SKIP_P5:-}" ] && { python3 /root/code/scripts/b0/p5_lora_check.py --out $OUT/p5 || echo "P5 FAILED (continuing with encode)"; }
# the container's CPU quota, not the host's core count (nproc), sizes the pool
Q=$(python3 - <<'P' || true
import os
q = None
try:  # cgroup v2
    a, b = open("/sys/fs/cgroup/cpu.max").read().split()
    q = None if a == "max" else int(a) // int(b)
except Exception:
    try:  # cgroup v1
        a = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read()); b = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        q = a // b if a > 0 else None
    except Exception:
        pass
print(q or len(os.sched_getaffinity(0)))
P
)
echo "cpu quota: $Q (nproc $(nproc))"
W=${WORKERS:-$(( Q > 4 ? Q - 2 : 2 ))}
# SHARD=i/n: encode every n-th sample; tar <split>_<i>.tar with metadata.csv renamed metadata.shard<i>.csv
# (train.sh merges them after extracting every <split>*.tar).
SFX=""; SA=""; [ -n "${SHARD:-}" ] && { SFX="_${SHARD%/*}"; SA="--shard $SHARD"; }
for split in ${SPLITS:-val train}; do
  extra=""; [ $split = val ] && [ -z "$SFX" ] && extra="--roundtrip 64 --overlays 16"
  if [ -n "${CROP_GEO:-}" ]; then aws s3 cp --quiet $CROP_GEO/obj_geo_$split.parquet /workspace/crop_geo_$split.parquet
    extra="$extra --crop-geo /workspace/crop_geo_$split.parquet"; fi
  # CROP_BOXES=<S3 prefix>: 2D boxes boxes_<CROP>_<split>.parquet there (scripts/pair/make_boxes.py, encode_b0 --crop-boxes)
  if [ -n "${CROP_BOXES:-}" ]; then aws s3 cp --quiet $CROP_BOXES/boxes_${CROP}_$split.parquet /workspace/crop_boxes_$split.parquet
    extra="$extra --crop-boxes /workspace/crop_boxes_$split.parquet"; fi
  [ $split = train ] && extra="$extra ${TRAIN_ENC_ARGS:-}"
  python3 /root/code/scripts/b0/encode_b0.py --split $split --out /workspace/b0 --data /workspace/data --workers $W $extra $CA $SA
  cp /workspace/b0/$split/encode_summary.json $OUT/encode_summary_$split$SFX.json
  [ -f /workspace/b0/$split/crop_geo.parquet ] && aws s3 cp --quiet /workspace/b0/$split/crop_geo.parquet $E/crop_geo_$split$SFX.parquet
  [ -f /workspace/b0/$split/p1_roundtrip.json ] && cp /workspace/b0/$split/p1_roundtrip.json $OUT/ && cp -r /workspace/b0/$split/p2 $OUT/p2
  [ -n "$SFX" ] && find /workspace/b0/$split -name metadata.csv -execdir mv {} metadata.shard${SFX#_}.csv \;
  tar -cf /workspace/$split$SFX.tar -C /workspace/b0 $split
  aws s3 cp --quiet /workspace/$split$SFX.tar $E/$split$SFX.tar
  aws s3 cp --quiet $OUT/encode_summary_$split$SFX.json $E/encode_summary_$split$SFX.json
  rm /workspace/$split$SFX.tar
done
