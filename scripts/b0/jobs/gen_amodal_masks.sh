# Amodal mask maps for the C1 crops (scripts/b0/gen_amodal_masks.py). Env: SPLITS (val train), SHARD (i/n), HEAD (S3 URI
# of the amodal_net checkpoint), ARGS. Writes s3://.../amodal_masks_v1/<part>_<split>[_<i>].tar (paths <split>/renders_cond/
# <key>/view00_mask{,_gt}.png, to extract over a crop encoding) + quality parquets and overlays in this job's out/.
set -ex
M=s3://xray-hands/train/b0_dexycb_s0_v1/amodal_masks_v1
HEAD=${HEAD:-s3://xray-hands/work/amodal_net/runs/T512_1124_2241/best.pt}
aws s3 cp --quiet $HEAD /workspace/amodal_head.pt
SFX=""; SA=""; [ -n "${SHARD:-}" ] && { SFX="_${SHARD%/*}"; SA="--shard $SHARD"; }
cd $PX
for split in ${SPLITS:-val train}; do
  python3 /root/code/scripts/b0/gen_amodal_masks.py --split $split --head /workspace/amodal_head.pt --out /workspace/am $SA ${ARGS:-}
  for part in hand obj; do
    tar -cf /workspace/${part}_$split$SFX.tar -C /workspace/am/$part $split
    aws s3 cp --quiet /workspace/${part}_$split$SFX.tar $M/${part}_$split$SFX.tar && rm /workspace/${part}_$split$SFX.tar
  done
  cp /workspace/am/quality_${split}_*.parquet $OUT/ || true
  rm -rf /workspace/am/hand/$split /workspace/am/obj/$split
done
cp -r /workspace/am/overlays $OUT/overlays || true
