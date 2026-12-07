# C1's hand LoRA on box-driven hand crops (the joint-flow eval frames). Encode the hand crops of the eval keys from a 2D
# box (BOXCOL of prep's meta_val: box_hand = the deployed v2 box, gt_box_hand = the GT vertex projection) with pad PAD
# at the oracle depth, then scripts/b0/eval_crop.py on exactly those keys. PARTS=hand,obj adds the C1-box object
# (its box-crop val encoding and LoRAs) and the soup. Env: ROW, BOXCOL, PAD, PARTS, LORA_{SS,512}_{HAND,OBJ}.
set -ex
W=/workspace; P=s3://xray-hands/work/joint/prep_v1; T=s3://xray-hands/train/b0_dexycb_s0_v1
aws s3 cp --quiet $P/meta_val.parquet $W/meta_val.parquet
aws s3 cp --quiet s3://xray-hands/work/joint/eval_keys.txt $W/eval_keys.txt
python3 - $W/meta_val.parquet $W/eval_keys.txt ${BOXCOL:-box_hand} $W/boxes.parquet <<'P'
import sys, pandas as pd
m = pd.read_parquet(sys.argv[1]); keys = [k.strip() for k in open(sys.argv[2]) if k.strip()]
m = m[m.key.isin(keys)]
pd.DataFrame({"key": m.key, "box": [list(map(float, b)) for b in m[sys.argv[3]]]}).to_parquet(sys.argv[4])
print(f"{len(m)} boxes from {sys.argv[3]}")
P
cd $PX
NW=$(( $(nproc) > 18 ? 16 : $(nproc) - 2 ))
python3 /root/code/scripts/b0/encode_b0.py --split val --out $W/ch --data $W/data --workers $NW --crop hand \
  --crop-pad ${PAD:-1.5} --crop-boxes $W/boxes.parquet
cp $W/ch/val/encode_summary.json $OUT/encode_summary.json
aws s3 cp --quiet $W/ch/val/crop_geo.parquet $OUT/crop_geo_val.parquet || true
mkdir -p $W/b0 $W/co $W/lora
aws s3 cp --quiet $T/encoded/val.tar - | tar -xf - -C $W/b0
VO=$W/ch/val
if [[ "${PARTS:-hand}" == *obj* ]]; then aws s3 cp --quiet $T/encoded_box_obj/val.tar - | tar -xf - -C $W/co; VO=$W/co/val; fi
aws s3 cp --quiet s3://xray-hands/masks/amodal_v1/dexycb/index.parquet $W/amodal_index.parquet
LA=""
for v in SS_HAND 512_HAND SS_OBJ 512_OBJ; do
  n=LORA_$v; [ -n "${!n:-}" ] || continue
  aws s3 cp --quiet ${!n} $W/lora/$v.pt
  f=$(echo $v | tr A-Z a-z); LA="$LA --lora-${f%%_*}-${f#*_} $W/lora/$v.pt"
done
python3 /root/code/scripts/b0/eval_crop.py --val-hand $W/ch/val --val-obj $VO --val-b0 $W/b0/val \
  --amodal-index $W/amodal_index.parquet --keys $W/eval_keys.txt --parts ${PARTS:-hand} --out $OUT/eval_${ROW} \
  --row ${ROW} --modes ${MODES:-ss,cascade512} $LA ${EVAL_ARGS:-}
