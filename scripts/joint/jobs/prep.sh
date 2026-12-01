# Joint-flow data prep (scripts/joint/prep_joint.py) on a light GPU pod (scripts/runpod/light_gpu_bootstrap.sh).
# Data: MANO, YCB meshes, DexYCB calibration and per-camera labels (streamed from the subject tarballs, labels and
# meta only), HaMeR's released checkpoint (geopavlakos/HaMeR space, pinned revision), the deployed val boxes
# (joint_val_boxes job). Val first with a sweep of hand-crop pads (HaMeR zero-shot MPJPE), then train at the best pad.
# Env: PADS (1.5,2.0,2.5), SPLITS (val train), LIMIT + SUBJECT (smoke test: one subject's labels, N samples),
# DST (S3 prefix of the outputs).
set -ex
W=/workspace; D=$W/data; DST=${DST:-s3://xray-hands/work/joint/prep_v1}
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q timm==1.0.15 einops trimesh rtree scipy pandas pyarrow pyyaml boto3 pillow
mkdir -p $D/mano $D/dexycb
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $D/mano/ && (cd $D/mano && python3 -m zipfile -e mano_v1_2.zip .)
aws s3 cp --quiet s3://xray-hands/raw/dexycb/models.tar.gz - | tar -xzf - -C $D/dexycb --wildcards '*textured_simple.obj'
aws s3 cp --quiet s3://xray-hands/raw/dexycb/calibration.tar.gz - | tar -xzf - -C $D/dexycb
# per-camera labels + meta from each ~12 GB subject tarball (images skipped), 10 in parallel
aws s3 ls s3://xray-hands/raw/dexycb/ | grep -oE '20[0-9]{6}-subject-[0-9]+\.tar\.gz' | grep "${SUBJECT:-}" | \
  xargs -P 10 -I{} sh -c "aws s3 cp --quiet s3://xray-hands/raw/dexycb/{} - | tar -xzf - -C $D/dexycb --wildcards --no-anchored 'labels_*.npz' meta.yml && echo labels {}"
du -sh $D/dexycb
HM=$W/hamer; mkdir -p $HM; REV=aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a
curl -sfL -o $HM/hamer.ckpt https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
curl -sfL -o $HM/mano_mean_params.npz https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/$REV/_DATA/data/mano_mean_params.npz
ls -la $HM
aws s3 cp --quiet s3://xray-hands/work/b0/jobs/joint_val_boxes/out/v2/eval_rows.parquet $W/val_boxes.parquet
aws s3 cp --quiet s3://xray-hands/work/joint/jitter.json $W/jitter.json
P="python3 scripts/joint/prep_joint.py --data $D --hamer $HM --jitter $W/jitter.json --out $W/jp --workers $(( $(nproc) - 4 ))"
L="${LIMIT:+--limit $LIMIT} ${SUBJECT:+--subject $SUBJECT}"
for sp in ${SPLITS:-val train}; do
  if [ $sp = val ]; then
    $P --split val --val-boxes $W/val_boxes.parquet --pads ${PADS:-1.5,2.0,2.5} $L
  else
    BEST=$(python3 -c "import json; print(json.load(open('$W/jp/pads_val.json'))['best'])")
    $P --split $sp --pads $BEST $L
  fi
  # hand npz into tars (outside $OUT: the bootstrap syncs $OUT every 2 minutes) of <= 12000 files; tables next to them
  (cd $W/jp/hand_$sp && ls | split -l 12000 - /tmp/list_${sp}_)
  i=0; for f in /tmp/list_${sp}_*; do tar -cf - -C $W/jp/hand_$sp -T $f | aws s3 cp --quiet - $DST/hand_${sp}_$i.tar; i=$((i+1)); done
  rm -rf $W/jp/hand_$sp
  for f in meta_$sp.parquet obj_geo_$sp.parquet pads_$sp.json summary_$sp.json state_stats.json; do
    [ -f $W/jp/$f ] && aws s3 cp --quiet $W/jp/$f $DST/$f && cp $W/jp/$f $OUT/ || true
  done
done
