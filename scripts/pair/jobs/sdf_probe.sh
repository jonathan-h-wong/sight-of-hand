# Linear signed-distance probe on the paired stage 1 model (scripts/pair/sdf_probe.py). Stage 1 only: any 80 GB GPU.
# Env: PAIR (pair checkpoint, S3), LORA_SS_HAND, LORA_SS_OBJ (the pair's init slots, S3), PROBE_ARGS.
# A 4-frame smoke run first (same pod), then the full pass + fit.
set -ex
W=/workspace; P=${PREP:-s3://xray-hands/work/joint/prep_v1}
mkdir -p $W/lora
for f in meta_val.parquet obj_geo_val.parquet; do aws s3 cp --quiet $P/$f $W/$f; done
aws s3 cp --quiet s3://xray-hands/work/joint/eval_keys.txt $W/eval_keys.txt
for v in PAIR LORA_SS_HAND LORA_SS_OBJ; do aws s3 cp --quiet ${!v} $W/lora/$v.pt; done
A="--meta $W/meta_val.parquet --obj-geo $W/obj_geo_val.parquet --keys $W/eval_keys.txt --pair $W/lora/PAIR.pt \
  --lora-ss-hand $W/lora/LORA_SS_HAND.pt --lora-ss-obj $W/lora/LORA_SS_OBJ.pt"
cd $PX
python3 /root/code/scripts/pair/sdf_probe.py $A --limit 4 --feat-dir $W/smoke_feats --out $OUT/sdf_smoke ${PROBE_ARGS:-}
rm -rf $W/smoke_feats
python3 /root/code/scripts/pair/sdf_probe.py $A --out $OUT/sdf_probe ${PROBE_ARGS:-}
