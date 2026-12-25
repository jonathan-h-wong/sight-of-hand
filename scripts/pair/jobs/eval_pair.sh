# Paired Pixal3D eval (scripts/pair/eval_pair.py) on an H100 pod (stage 2's NATTEN wheel is sm90-only).
# Weights: PAIR (S3 checkpoint) or, without it, LORA_SS_HAND + LORA_SS_OBJ (the pair at init); LORA_512_HAND,
# LORA_512_OBJ (stage 2 per part). Env: ROW, HAND_PAD (1.5), AMODAL (S3 prefix with val.tar), EVAL_ARGS
# (--shard i/n, --no-exchange, --no-box-gate, --hard-amodal). KEYS: S3 key list
# (default: the C1 / joint-flow val keys); PREP: prep prefix holding meta_val.parquet + obj_geo_val.parquet.
# OBJ_DEPTHS (e.g. "gt hand learned"): one run per object-depth mode (eval_pair --obj-depth), rows <ROW>_<mode>, out
#   eval_<ROW>_<mode>; RHO_HEAD (S3 rho_head.pt) for learned. Unset = the oracle depth as before.
# OBJ_FROM_BOX=1: no obj_geo; the object crop is box_crop(meta box_obj, oracle depth, pad 1.5), as the hand's.
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}
mkdir -p $W/lora
aws s3 cp --quiet $P/meta_val.parquet $W/meta_val.parquet
OG="--obj-geo $W/obj_geo_val.parquet"
if [ -n "${OBJ_FROM_BOX:-}" ]; then OG=""; else aws s3 cp --quiet $P/obj_geo_val.parquet $W/obj_geo_val.parquet; fi
aws s3 cp --quiet ${KEYS:-s3://xray-hands/work/joint/eval_keys.txt} $W/eval_keys.txt
for v in PAIR LORA_SS_HAND LORA_SS_OBJ LORA_512_HAND LORA_512_OBJ; do
  [ -n "${!v:-}" ] && aws s3 cp --quiet ${!v} $W/lora/$v.pt
done
WA="--lora-512-hand $W/lora/LORA_512_HAND.pt --lora-512-obj $W/lora/LORA_512_OBJ.pt"
if [ -n "${PAIR:-}" ]; then WA="$WA --pair $W/lora/PAIR.pt"
else WA="$WA --lora-ss-hand $W/lora/LORA_SS_HAND.pt --lora-ss-obj $W/lora/LORA_SS_OBJ.pt"; fi
if [ -n "${AMODAL:-}" ]; then mkdir -p $W/am; aws s3 cp --quiet $AMODAL/val.tar - | tar -xf - -C $W/am; WA="$WA --amodal-dir $W/am/val"; fi
# IMAGES_TAR (S3 tar) + IMAGES_DIR (dir inside it): replacement frames <dir>/<key>.jpg (--image-dir), e.g. Cycles twins
if [ -n "${IMAGES_TAR:-}" ]; then mkdir -p $W/img; aws s3 cp --quiet $IMAGES_TAR - | tar -xf - -C $W/img
  WA="$WA --image-dir $W/img/$IMAGES_DIR"; fi
if [ -n "${RHO_HEAD:-}" ]; then aws s3 cp --quiet $RHO_HEAD $W/rho_head.pt; WA="$WA --rho-head $W/rho_head.pt"; fi
# SENSOR: S3 prefix of <key>.png aligned depth (mm) for --obj-depth sensor
# HAND_FROM: S3 prefix of <key>.npz predicted hands (hand_v_cam, e.g. the HORT run's WiLoR) for --hand-from
if [ -n "${HAND_FROM:-}" ]; then aws s3 sync --quiet $HAND_FROM $W/wilor --exclude "*" --include "*.npz"; WA="$WA --hand-from $W/wilor"; fi
if [ -n "${SENSOR:-}" ]; then aws s3 sync --quiet $SENSOR $W/sensor; WA="$WA --sensor-dir $W/sensor"; fi
if [ -n "${RHO_HEAD_EXTRA:-}" ]; then aws s3 cp --quiet $RHO_HEAD_EXTRA $W/rho_extra.pt; WA="$WA --rho-head-extra $W/rho_extra.pt"; fi
if [ -n "${PAIR_REFINE:-}" ]; then aws s3 cp --quiet $PAIR_REFINE $W/lora/PAIR_REFINE.pt; WA="$WA --pair-refine $W/lora/PAIR_REFINE.pt"; fi  # stage 1.2 grounding LoRAs
cd $PX
if [ -z "${OBJ_DEPTHS:-}" ]; then
  python3 /root/code/scripts/pair/eval_pair.py --meta $W/meta_val.parquet $OG \
    --keys $W/eval_keys.txt --hand-pad ${HAND_PAD:-1.5} $WA --row ${ROW:-pair} --out $OUT/eval_${ROW:-pair} ${EVAL_ARGS:-}
else
  for dm in $OBJ_DEPTHS; do
    python3 /root/code/scripts/pair/eval_pair.py --meta $W/meta_val.parquet $OG \
      --keys $W/eval_keys.txt --hand-pad ${HAND_PAD:-1.5} $WA --row ${ROW:-pair}_$dm --out $OUT/eval_${ROW:-pair}_$dm \
      --obj-depth $dm ${EVAL_ARGS:-}
  done
fi
