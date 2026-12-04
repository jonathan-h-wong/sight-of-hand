# Deep supervision targets (scripts/pair/prep_sdf.py): per-token signed distance to the partner GT surface, train and
# val. CPU work on a b0 GPU pod (needs the mesh stack). Crop records: the hand encoding's (EH) and prep's object ones.
# Output: $DEST/{train,val}.tar of <key>.npz. Env: EH, DEST, LIMIT (smoke).
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}; T=s3://xray-hands/train/b0_dexycb_s0_v1
EH=${EH:-$T/encoded_box_hand_p15}; DEST=${DEST:-s3://xray-hands/work/pair/sdf_p15}
mkdir -p $W/geo
for f in $(aws s3 ls $EH/ | awk '/crop_geo_.*\.parquet/{print $4}'); do aws s3 cp --quiet $EH/$f $W/geo/$f; done
for f in obj_geo_train.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
NW=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))
for s in val train; do
  python3 /root/code/scripts/pair/prep_sdf.py --hand-geo "$W/geo/crop_geo_${s}*.parquet" --obj-geo $W/obj_geo_$s.parquet \
    --workers $NW --out $W/sdf/$s ${LIMIT:+--limit $LIMIT}
  cp $W/sdf/$s/summary.json $OUT/sdf_summary_$s.json
  tar -cf $W/$s.tar -C $W/sdf $s && aws s3 cp --quiet $W/$s.tar $DEST/$s.tar && rm $W/$s.tar
done
