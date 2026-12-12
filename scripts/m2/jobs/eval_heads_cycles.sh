# Prompted amodal heads on the Cycles renders (no training): INSID3 prompts on the m2_scene_v3c val frames
# (insid3_m2.sh, AS_IS), then every head on DexYCB box-test val, Embree val (prompted_v2 / v3 val parts) and Cycles
# val. Light GPU pod (scripts/runpod/light_gpu_bootstrap.sh). Results: $OUT/eval_rows.parquet, $OUT/eval.txt.
set -ex
W=/workspace; J=s3://xray-hands/work/b0/jobs; PC=s3://xray-hands/work/m2/prompted_v3c
if ! aws s3 ls $PC/val_part_0.tar > /dev/null 2>&1; then
  SRC=s3://xray-hands/train/m2_scene_v3c DST=$PC AS_IS=1 SPLIT=val PART=0 NPARTS=1 MAX_FRAMES=${MAX_FRAMES:-1500} \
    bash scripts/m2/jobs/insid3_m2.sh
fi
pip install -q transformers==4.57.3 opencv-python-headless einops scipy pandas pyarrow pillow boto3
mkdir -p $W/data $W/ck $W/v/embree_v2 $W/v/embree_v3 $W/v/cycles
aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $W/data
aws s3 sync --quiet $J/insid3_box_v1/out/s1024/masks $W/insid3_masks
aws s3 cp --quiet s3://xray-hands/work/m2/prompted_v2/val_part_0.tar - | tar -xf - -C $W/v/embree_v2
aws s3 cp --quiet s3://xray-hands/work/m2/prompted_v3/val_part_0.tar - | tar -xf - -C $W/v/embree_v3
aws s3 cp --quiet $PC/val_part_0.tar - | tar -xf - -C $W/v/cycles
for h in prompted_amodal_v2 m2v2_prompted m2v3_prompted; do aws s3 cp --quiet $J/$h/out/run/ckpt.pt $W/ck/$h.pt; done
python3 scripts/insid3/train_prompted.py --out $OUT --val-data $W/data --insid3-masks $W/insid3_masks \
  --eval-only real=$W/ck/prompted_amodal_v2.pt,embree_v2=$W/ck/m2v2_prompted.pt,embree_v3=$W/ck/m2v3_prompted.pt \
  --synth-val embree_v2=$W/v/embree_v2,embree_v3=$W/v/embree_v3,cycles=$W/v/cycles 2>&1 | tee $OUT/eval.txt
