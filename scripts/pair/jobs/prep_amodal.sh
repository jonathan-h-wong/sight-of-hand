# Amodal token channels (scripts/pair/prep_amodal.py) on a CPU-heavy pod: GT amodal_v1 masks (optionally corrupted),
# sampled at each part's token centres. Needs the hand encoding's crop records (EH) and prep's object records (PREP).
# Output: $DEST/{train,val}.tar of <key>.npz. Env: CORRUPT (3), DEST (s3://xray-hands/work/pair/amodal_v1).
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}; T=s3://xray-hands/train/b0_dexycb_s0_v1
EH=${EH:-$T/encoded_box_hand}; DEST=${DEST:-s3://xray-hands/work/pair/amodal_v1}
mkdir -p $W/geo
for f in $(aws s3 ls $EH/ | awk '/crop_geo_.*\.parquet/{print $4}'); do aws s3 cp --quiet $EH/$f $W/geo/$f; done
for f in obj_geo_train.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
aws s3 cp --quiet s3://xray-hands/masks/amodal_v1/dexycb/index.parquet $W/amodal_index.parquet
NW=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))
for s in val train; do
  python3 /root/code/scripts/pair/prep_amodal.py --hand-geo "$W/geo/crop_geo_${s}*.parquet" --obj-geo $W/obj_geo_$s.parquet \
    --amodal-index $W/amodal_index.parquet --corrupt ${CORRUPT:-3} --workers $NW --out $W/am/$s
  cp $W/am/$s/summary.json $OUT/amodal_summary_$s.json
  tar -cf $W/$s.tar -C $W/am $s && aws s3 cp --quiet $W/$s.tar $DEST/$s.tar && rm $W/$s.tar
done
