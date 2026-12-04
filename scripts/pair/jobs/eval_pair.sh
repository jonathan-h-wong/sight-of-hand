# Paired Pixal3D eval (scripts/pair/eval_pair.py) on an H100 pod (stage 2's NATTEN wheel is sm90-only).
# Weights: PAIR (S3 checkpoint) or, without it, LORA_SS_HAND + LORA_SS_OBJ (the pair at init); LORA_512_HAND,
# LORA_512_OBJ (stage 2 per part). Env: ROW, HAND_PAD (1.5), AMODAL (S3 prefix with val.tar), EVAL_ARGS
# (--shard i/n, --no-exchange, --no-box-gate, --hard-amodal, --probe-only). PROBE: joint probe checkpoint (S3). KEYS: S3 key list
# (default: the C1 / joint-flow val keys); PREP: prep prefix holding meta_val.parquet + obj_geo_val.parquet.
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}
mkdir -p $W/lora
for f in meta_val.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
aws s3 cp --quiet ${KEYS:-s3://xray-hands/work/joint/eval_keys.txt} $W/eval_keys.txt
for v in PAIR LORA_SS_HAND LORA_SS_OBJ LORA_512_HAND LORA_512_OBJ; do
  [ -n "${!v:-}" ] && aws s3 cp --quiet ${!v} $W/lora/$v.pt
done
WA="--lora-512-hand $W/lora/LORA_512_HAND.pt --lora-512-obj $W/lora/LORA_512_OBJ.pt"
if [ -n "${PAIR:-}" ]; then WA="$WA --pair $W/lora/PAIR.pt"
else WA="$WA --lora-ss-hand $W/lora/LORA_SS_HAND.pt --lora-ss-obj $W/lora/LORA_SS_OBJ.pt"; fi
if [ -n "${PROBE:-}" ]; then aws s3 cp --quiet $PROBE $W/lora/probe.pt; WA="$WA --joint-probe $W/lora/probe.pt"; fi
if [ -n "${AMODAL:-}" ]; then mkdir -p $W/am; aws s3 cp --quiet $AMODAL/val.tar - | tar -xf - -C $W/am; WA="$WA --amodal-dir $W/am/val"; fi
cd $PX
python3 /root/code/scripts/pair/eval_pair.py --meta $W/meta_val.parquet --obj-geo $W/obj_geo_val.parquet \
  --keys $W/eval_keys.txt --hand-pad ${HAND_PAD:-1.5} $WA --row ${ROW:-pair} --out $OUT/eval_${ROW:-pair} ${EVAL_ARGS:-}
