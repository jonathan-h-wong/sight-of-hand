# Domain-gap probes for the prompted amodal heads (eval only, nothing trains), on a light GPU pod
# (scripts/runpod/light_gpu_bootstrap.sh):
#   (1) background swap  twin_comp_raw / twin_comp_match: Cycles hand + YCB object composited over the real DexYCB
#                        box-test photos (real background, arm, clutter)      [scripts/m2/twin_dexycb.py]
#   (2) object swap      twin_hdri: DexYCB's objects, grasps and cameras rendered the synthetic way (HDRI, synthetic
#                        arm + table), vs Cycles val (Objaverse objects, ForeHOI grasps)
#   (3) camera stats     cycles_cam / twin_hdri_cam: DexYCB-matched colour, sharpness and noise   [camera_match.py]
# then INSID3 (box test, real DexYCB refs for the twins; the synthetic refs, matched too, for cycles_cam) and every
# head (real / embree_v2 / embree_v3) on every set. Results: $OUT/eval.txt, $OUT/eval_rows.parquet, twins.parquet.
set -ex
W=/workspace; J=s3://xray-hands/work/b0/jobs; S=$W/s
apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 \
  libsm6 libice6 libegl1 xz-utils > /dev/null
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q trimesh embreex rtree scipy libigl pillow opencv-python-headless pygltflib pandas pyarrow boto3 pyyaml \
  einops scikit-learn pycocotools torchmetrics termcolor matplotlib transformers==4.57.3
BV=4.2.23; curl -sL https://download.blender.org/release/Blender4.2/blender-$BV-linux-x64.tar.xz | tar -xJ -C $W
BL=$W/blender-$BV-linux-x64/blender
mkdir -p $S/mano $S/hdri $S/hand_tex $S/data $S/ycb $S/npz $S/ck
aws s3 cp --quiet s3://xray-hands/raw/mano/mano_v1_2.zip $S/mano/ && (cd $S/mano && python3 -m zipfile -e mano_v1_2.zip .)
aws s3 sync --quiet s3://xray-hands/work/m2/hand_tex_v2/ $S/hand_tex/
aws s3 cp --quiet s3://xray-hands/work/insid3/box_test_v1/data.tar - | tar -xf - -C $S/data
aws s3 cp --quiet s3://xray-hands/raw/dexycb/calibration.tar.gz - | tar -xzf - -C $S
aws s3 cp --quiet s3://xray-hands/raw/dexycb/models.tar.gz - | tar -xzf - -C $S/ycb --wildcards '*textured_simple.obj*' '*texture_map.png'
aws s3 ls s3://xray-hands/raw/polyhaven/hdri_2k/ | awk '{print $4}' | grep '\.hdr$' > $W/hdri.txt
python3 - <<'PY'
import random
names = set(open("scripts/m2/polyhaven_indoor.txt").read().split())
a = [l.strip() for l in open("/workspace/hdri.txt") if l.strip()]
ind = [x for x in a if x.rsplit("_", 1)[0] in names]
rest = [x for x in a if x not in set(ind)]
random.Random(0).shuffle(rest)
open("/workspace/hdri_pick.txt", "w").write("\n".join(ind + rest[:100]))
PY
xargs -P 16 -I{} aws s3 cp --quiet s3://xray-hands/raw/polyhaven/hdri_2k/{} $S/hdri/{} < $W/hdri_pick.txt
# the box-test queries' samples (hand_v, obj_pose, K) from the b0 DexYCB shards
python3 - <<'PY'
import io, tarfile, boto3, pandas as pd
s3 = boto3.client("s3"); B = "xray-hands"
q = set(pd.read_parquet("/workspace/s/data/queries.parquet").key)
ks = [o["Key"] for o in s3.list_objects_v2(Bucket=B, Prefix="train/b0_dexycb_s0_v1/parts/index_")["Contents"]]
ix = pd.concat([pd.read_parquet(io.BytesIO(s3.get_object(Bucket=B, Key=k)["Body"].read())) for k in ks])
ix = ix[ix.key.isin(q)]
for sh in ix.shard.unique():
    with tarfile.open(fileobj=s3.get_object(Bucket=B, Key=f"train/b0_dexycb_s0_v1/shards/{sh}")["Body"], mode="r|") as tf:
        for m in tf:
            if m.name.endswith(".npz") and m.name[:-4] in q:
                open(f"/workspace/s/npz/{m.name}", "wb").write(tf.extractfile(m).read())
print(len(ix), "query samples")
PY
# (1)(2) twins (DEVICE=CPU with CYC_THREADS=8 and WORKERS ~ vCPUs / 8 also works)
# stages are checkpointed to $P so a rerun resumes (twins, INSID3 on the twins / cycles_cam)
TW=$W/tw; P=s3://xray-hands/work/m2/gap_probes
have() { aws s3 ls $P/$1 > /dev/null 2>&1; }
if have tw.tar; then aws s3 cp --quiet $P/tw.tar - | tar -xf - -C $W; else
(cd scripts/m2 && python3 twin_dexycb.py --data $S/data --npz $S/npz --ycb $S/ycb/models --calib $S/calibration \
  --mano-dir $S/mano/mano_v1_2/models --hdri $S/hdri --hand-tex $S/hand_tex --uv-dir $S/hand_tex --blender $BL \
  --out $TW --workers ${WORKERS:-8} --samples ${SAMPLES:-64} --device ${DEVICE:-GPU} ${LIMIT:+--limit $LIMIT}) 2>&1 | grep -v libpng
[ -n "$LIMIT" ] || tar -cf - -C $W tw | aws s3 cp --quiet - $P/tw.tar; fi
cp $TW/twins.parquet $OUT/
# (3) camera statistics: fit on the DexYCB references (train split)
python3 scripts/m2/camera_match.py fit --real $S/data/refs --out $OUT/dexycb_cam.parquet
python3 scripts/m2/camera_match.py apply --stats $OUT/dexycb_cam.parquet --src $TW/hdri/queries --dst $TW/hdri_cam/queries
for m in comp_raw comp_match hdri hdri_cam; do  # box-test layout: real refs, GT masks of the real frames
  cp -r $S/data/refs $S/data/refs.parquet $TW/$m/ && cp $S/data/queries/*.png $TW/$m/queries/
  python3 - "$TW/$m" <<'PY'
import sys, pandas as pd
from pathlib import Path
d = Path(sys.argv[1]); q = pd.read_parquet("/workspace/s/data/queries.parquet")
q[[(d / "queries" / f"{k}.jpg").exists() for k in q.key]].to_parquet(d / "queries.parquet")
PY
done
# Cycles val (prompted_v3c), frames and its synthetic INSID3 refs camera-matched, INSID3 re-run
mkdir -p $W/cv $W/cv_refs $W/cvc_raw $W/cvc_refs
aws s3 cp --quiet s3://xray-hands/work/m2/prompted_v3c/val_part_0.tar - | tar -xf - -C $W/cv
aws s3 cp --quiet s3://xray-hands/work/m2/prompted_v3c/val_refs_0.tar - | tar -xf - -C $W/cv_refs
python3 scripts/m2/camera_match.py apply --stats $OUT/dexycb_cam.parquet --src $W/cv --dst $W/cvc
python3 scripts/m2/camera_match.py apply --stats $OUT/dexycb_cam.parquet --src $W/cv_refs --dst $W/cvc_refs
rm -f $W/cvc/*_ins.png
# INSID3
git clone -q https://github.com/visinf/insid3 $W/insid3 && git -C $W/insid3 checkout -q 0c165a10cf52ab91f335883d06260de86854adbe
git clone -q https://github.com/facebookresearch/dinov3 $W/dinov3 && git -C $W/dinov3 checkout -q 6876159a11b4df116f30f667f8c9888617df0751
WF=$W/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
curl -sfL -o $WF https://huggingface.co/xysun917/dinov3-vitl16/resolve/main/$(basename $WF)
[ "$(sha256sum $WF | cut -c1-8)" = 8aa4cbdd ] || { echo "DINOv3 weights hash mismatch"; exit 1; }
if have cvc_ins.tar; then aws s3 cp --quiet $P/cvc_ins.tar - | tar -xf - -C $W/cvc; else
python3 scripts/insid3/insid3_train_masks.py --frames $W/cvc --refs $W/cvc_refs --insid3 $W/insid3 --dinov3 $W/dinov3 \
  --weights $WF --shots 5 --check 2 2> >(grep -v '%' >&2)
(cd $W/cvc && ls | grep '_ins\.png$' | tar -cf - -T - | aws s3 cp --quiet - $P/cvc_ins.tar); fi
for m in comp_raw comp_match hdri hdri_cam; do
  if have bt_$m.tar; then aws s3 cp --quiet $P/bt_$m.tar - | tar -xf - -C $W; continue; fi
  python3 scripts/insid3/box_test.py --data $TW/$m --insid3 $W/insid3 --dinov3 $W/dinov3 --weights $WF --shots 5 \
    --image-size 1024 --n-vis 0 --out $W/bt_$m 2> >(grep -v '%' >&2)
  tar -cf - -C $W bt_$m | aws s3 cp --quiet - $P/bt_$m.tar
done
for m in comp_raw comp_match hdri hdri_cam; do cp $W/bt_$m/rows.parquet $OUT/insid3_rows_$m.parquet || true; done
# heads x sets
aws s3 sync --quiet $J/insid3_box_v1/out/s1024/masks $W/insid3_masks
mkdir -p $W/v/cycles && aws s3 cp --quiet s3://xray-hands/work/m2/prompted_v3c/val_part_0.tar - | tar -xf - -C $W/v/cycles
for h in prompted_amodal_v2 m2v2_prompted m2v3_prompted; do aws s3 cp --quiet $J/$h/out/run/ckpt.pt $S/ck/$h.pt; done
VS=""; for m in comp_raw comp_match hdri hdri_cam; do VS="$VS,twin_$m=$TW/$m:$W/bt_$m/masks"; done
python3 scripts/insid3/train_prompted.py --out $OUT --val-data $S/data --insid3-masks $W/insid3_masks \
  --val-sets ${VS#,} --synth-val cycles=$W/v/cycles,cycles_cam=$W/cvc \
  --eval-only real=$S/ck/prompted_amodal_v2.pt,embree_v2=$S/ck/m2v2_prompted.pt,embree_v3=$S/ck/m2v3_prompted.pt \
  2>&1 | tee $OUT/eval.txt
# a few frames of every set for the write-up
python3 - <<'PY'
import os, shutil, pandas as pd
q = pd.read_parquet("/workspace/s/data/queries.parquet").sample(12, random_state=0).key
os.makedirs("/workspace/out/samples", exist_ok=True)
for m in ["comp_raw", "comp_match", "hdri", "hdri_cam"]:
    for k in q:
        p = f"/workspace/tw/{m}/queries/{k}.jpg"
        if os.path.exists(p):
            shutil.copy(p, f"/workspace/out/samples/{m}__{k}.jpg")
PY
