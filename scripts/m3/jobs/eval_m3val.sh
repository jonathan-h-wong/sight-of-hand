# Paired eval (scripts/pair/eval_pair.py) on the M3 held-out val frames, one pod per model, the three datasets in turn
# (s3://xray-hands/work/m3/eval_m3val_v1/keys_<ds>.txt: 40 contact frames each, spread over val sequences).
# Boxes: the M3 val box tables (GT + DexYCB v2 jitter, boxes_<ds>_v1/meta_val.parquet), object crop records
# (obj_geo_val.parquet), oracle depth and matte, as E1. Same frames and boxes for every model.
# Env: PAIR, LORA_512_HAND, LORA_512_OBJ (S3), ROW, SETS (default "ho3d hoi4d arctic"), EVAL_ARGS.
# OBJ_DEPTHS (e.g. "hand union"): one run per object-depth mode (eval_pair --obj-depth), rows <ROW>_<mode>,
#   out eval_<ds>_<mode>; unset = the oracle depth as before. RHO_HEAD (S3 rho_head.pt) for --obj-depth learned.
#   SENSOR (S3 prefix of <ds>/<key>.png depth, mm) for --obj-depth sensor.
#   bash scripts/runpod/b0_submit.sh JOB scripts/m3/jobs/eval_m3val.sh GPU 14400 150 ROW=... PAIR=... LORA_512_*=...
set -ex
W=/workspace; E=${EVAL_KEYS:-s3://xray-hands/work/m3/eval_m3val_v1}  # EVAL_KEYS: another keys_<ds>.txt prefix
mkdir -p $W/lora
for v in PAIR LORA_512_HAND LORA_512_OBJ; do aws s3 cp --quiet ${!v} $W/lora/$v.pt; done
RH=""
if [ -n "${RHO_HEAD:-}" ]; then aws s3 cp --quiet $RHO_HEAD $W/rho_head.pt; RH="--rho-head $W/rho_head.pt"; fi
cd $PX
for ds in ${SETS:-ho3d hoi4d arctic}; do
  B=s3://xray-hands/work/m3/boxes_${ds}_v1; mkdir -p $W/$ds
  aws s3 cp --quiet $B/meta_val.parquet $W/$ds/meta_val.parquet
  aws s3 cp --quiet $B/obj_geo_val.parquet $W/$ds/obj_geo_val.parquet
  aws s3 cp --quiet $E/keys_$ds.txt $W/$ds/keys.txt
  SD=""
  if [ -n "${SENSOR:-}" ]; then aws s3 sync --quiet $SENSOR/$ds $W/sensor/$ds; SD="--sensor-dir $W/sensor/$ds"; fi
  HF=""  # HAND_FROM: S3 prefix with {ds} of <key>.npz predicted hands (hand_v_cam, the HORT run's WiLoR); mirror flags from GT
  if [ -n "${HAND_FROM:-}" ]; then aws s3 sync --quiet ${HAND_FROM//\{ds\}/$ds} $W/wilor/$ds --exclude "*" --include "*.npz"
    aws s3 cp --quiet s3://xray-hands/eval/m3_heldout_v2/$ds/gt.npz $W/$ds/gt.npz
    HF="--hand-from $W/wilor/$ds --hand-mirror-gt $W/$ds/gt.npz"; fi
  for dm in ${OBJ_DEPTHS:-gt}; do
    if [ "$dm" = gt ]; then R=${ROW:-pair}; O=$OUT/eval_$ds; else R=${ROW:-pair}_$dm; O=$OUT/eval_${ds}_$dm; fi
    python3 /root/code/scripts/pair/eval_pair.py --meta $W/$ds/meta_val.parquet --obj-geo $W/$ds/obj_geo_val.parquet \
      --keys $W/$ds/keys.txt --prefix train/m3_${ds}_v1 --pair $W/lora/PAIR.pt \
      --lora-512-hand $W/lora/LORA_512_HAND.pt --lora-512-obj $W/lora/LORA_512_OBJ.pt \
      --row $R --out $O --obj-depth $dm $RH $([ "$dm" = sensor ] && echo $SD) $HF ${EVAL_ARGS:-}
  done
done
