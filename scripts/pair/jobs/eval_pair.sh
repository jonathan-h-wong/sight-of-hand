# Paired Pixal3D eval (scripts/pair/eval_pair.py) on an H100 pod (stage 2's NATTEN wheel is sm90-only).
# Weights: PAIR (S3 checkpoint) or, without it, LORA_SS_HAND + LORA_SS_OBJ (the pair at init); LORA_512_HAND,
# LORA_512_OBJ (stage 2 per part) or PAIR_512 (paired stage 2, train_pair_s2.py; ALSO_XOFF=1 adds a second pass with
# its exchange off, row <ROW>_xoff). Env: ROW, HAND_PAD (1.5), AMODAL (S3 prefix with val.tar), EVAL_ARGS
# (--shard i/n, --no-exchange, --no-box-gate, --hard-amodal). KEYS: S3 key list
# (default: the C1 / joint-flow val keys); PREP: prep prefix holding meta_val.parquet + obj_geo_val.parquet.
# OBJ_FROM_BOX=1: no obj_geo; the object crop is box_crop(meta box_obj, oracle depth, pad 1.5), as the hand's.
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}
mkdir -p $W/lora
aws s3 cp --quiet $P/meta_val.parquet $W/meta_val.parquet
OG="--obj-geo $W/obj_geo_val.parquet"
if [ -n "${OBJ_FROM_BOX:-}" ]; then OG=""; else aws s3 cp --quiet $P/obj_geo_val.parquet $W/obj_geo_val.parquet; fi
aws s3 cp --quiet ${KEYS:-s3://xray-hands/work/joint/eval_keys.txt} $W/eval_keys.txt
for v in PAIR LORA_SS_HAND LORA_SS_OBJ LORA_512_HAND LORA_512_OBJ PAIR_512; do
  [ -n "${!v:-}" ] && aws s3 cp --quiet ${!v} $W/lora/$v.pt
done
if [ -n "${PAIR_512:-}" ]; then WA="--pair-512 $W/lora/PAIR_512.pt"
else WA="--lora-512-hand $W/lora/LORA_512_HAND.pt --lora-512-obj $W/lora/LORA_512_OBJ.pt"; fi
if [ -n "${PAIR:-}" ]; then WA="$WA --pair $W/lora/PAIR.pt"
else WA="$WA --lora-ss-hand $W/lora/LORA_SS_HAND.pt --lora-ss-obj $W/lora/LORA_SS_OBJ.pt"; fi
if [ -n "${AMODAL:-}" ]; then mkdir -p $W/am; aws s3 cp --quiet $AMODAL/val.tar - | tar -xf - -C $W/am; WA="$WA --amodal-dir $W/am/val"; fi
# IMAGES_TAR (S3 tar) + IMAGES_DIR (dir inside it): replacement frames <dir>/<key>.jpg (--image-dir), e.g. Cycles twins
if [ -n "${IMAGES_TAR:-}" ]; then mkdir -p $W/img; aws s3 cp --quiet $IMAGES_TAR - | tar -xf - -C $W/img
  WA="$WA --image-dir $W/img/$IMAGES_DIR"; fi
cd $PX
python3 /root/code/scripts/pair/eval_pair.py --meta $W/meta_val.parquet $OG \
  --keys $W/eval_keys.txt --hand-pad ${HAND_PAD:-1.5} $WA --row ${ROW:-pair} --out $OUT/eval_${ROW:-pair} ${EVAL_ARGS:-}
if [ -n "${PAIR_512:-}" ] && [ -n "${ALSO_XOFF:-}" ]; then
  python3 /root/code/scripts/pair/eval_pair.py --meta $W/meta_val.parquet $OG --keys $W/eval_keys.txt \
    --hand-pad ${HAND_PAD:-1.5} $WA --no-exchange-512 --row ${ROW:-pair}_xoff --out $OUT/eval_${ROW:-pair}_xoff ${EVAL_ARGS:-}
fi
