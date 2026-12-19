# M3-real mixed training on a Pixal3D GPU pod (b0_gpu_bootstrap.sh), one chunk per submission (docs/m3_training_plan.md).
# MODE=pair: paired stage 1 (scripts/pair/train_pair.py), MODE=s2 PART=hand|obj: stage 2 shape512 LoRA (train_b0.py),
# MODE=pair512: paired stage 2 (scripts/pair/train_pair_s2.py).
# Chunks: resubmit the SAME job name with a larger STEPS (global step target); the run resumes from the checkpoints this
# job synced to s3://xray-hands/work/b0/jobs/$JOB/out/ and the WSD schedule keeps its LR (constant until DECAY_START).
# Env: SOURCES ("dexycb ho3d arctic hoi4d"), MIX (name=w,...), STEPS, DECAY_START / DECAY_STEPS (final chunk only),
#      INIT_HAND / INIT_OBJ (MODE=pair512: S3 LoRAs for the slots), SAVE_EVERY, RUN_NAME, TRAIN_ARGS, SMOKE=1 (G2: 200 steps with a stop and resume at 100; nothing kept).
set -ex -o pipefail
T=s3://xray-hands/train; WM=s3://xray-hands/work/m3; J=s3://xray-hands/work/b0/jobs/$JOB; Wd=/workspace
SOURCES=${SOURCES:-"dexycb ho3d arctic hoi4d"}
MIX=${MIX:-"dexycb=0.35,arctic=0.30,hoi4d=0.20,ho3d=0.15"}
src() {  # name -> "EH EO NSHARDS META"
  case $1 in
    dexycb) echo "$T/b0_dexycb_s0_v1/encoded_box_hand_p15 $T/b0_dexycb_s0_v1/encoded_box_obj 3 s3://xray-hands/work/joint/prep_v1" ;;
    ho3d) echo "$T/m3_ho3d_v1/encoded_box_hand_p15 $T/m3_ho3d_v1/encoded_box_obj_p15 2 $WM/boxes_ho3d_v1" ;;
    arctic) echo "$T/m3_arctic_v1/encoded_box_hand_p15 $T/m3_arctic_v1/encoded_box_obj_p15 4 $WM/boxes_arctic_v1" ;;
    hoi4d) echo "$T/m3_hoi4d_v1/encoded_box_hand_p15 $T/m3_hoi4d_v1/encoded_box_obj_p15 3 $WM/boxes_hoi4d_v1" ;;
    *) echo "unknown source $1" >&2; exit 1 ;;
  esac
}
NEED_OBJ=1; NEED_HAND=1
[ "$MODE" = s2 ] && { [ "$PART" = hand ] && NEED_OBJ=""; [ "$PART" = obj ] && NEED_HAND=""; }
HD=""; OD=""; mkdir -p $Wd/geo $Wd/meta
for s in $SOURCES; do
  read -r EH EO N META <<< "$(src $s)"
  for pe in "hand $EH $NEED_HAND" "obj $EO $NEED_OBJ"; do
    set -- $pe; [ -n "${3:-}" ] || continue
    d=$Wd/$1/$s; mkdir -p $d
    [ -f $d/.fetched ] && continue
    for t in $(seq -f "train_%g" 0 $((N - 1))) val; do aws s3 cp --quiet $2/$t.tar - | tar -xf - -C $d; done
    for f in $(aws s3 ls $2/ | awk '/crop_geo_.*\.parquet/{print $4}'); do aws s3 cp --quiet $2/$f $Wd/geo/${1}_${s}_$f; done
    touch $d/.fetched
  done
  for f in meta_train meta_val obj_geo_train obj_geo_val; do aws s3 cp --quiet $META/$f.parquet $Wd/meta/${s}_$f.parquet || true; done
  HD="$HD,$s=$Wd/hand/$s"; OD="$OD,$s=$Wd/obj/$s"
done
HD=${HD#,}; OD=${OD#,}
python3 - <<'PY'
import glob, os, pandas as pd
for d in sorted({os.path.dirname(f) for f in glob.glob("/workspace/*/*/*/**/metadata.shard*.csv", recursive=True)}):
    fs = sorted(glob.glob(f"{d}/metadata.shard*.csv"))
    pd.concat([pd.read_csv(f) for f in fs]).to_csv(f"{d}/metadata.csv", index=False)
    print(d, len(fs), "shards ->", len(pd.read_csv(f"{d}/metadata.csv")), "rows")
PY
SCH="--schedule wsd"
[ -n "${DECAY_START:-}" ] && SCH="$SCH --decay-start $DECAY_START --decay-steps ${DECAY_STEPS:-0}"
if [ "$MODE" = pair ]; then
  SUB=pair
  A="--hand-data $HD --obj-data $OD --val-hand-data $HD --val-obj-data $OD --hand-geo $Wd/geo/hand_*crop_geo_*.parquet \
    --obj-geo $Wd/meta/*_obj_geo_*.parquet --meta $Wd/meta/*_meta_*.parquet --mix-weights $MIX $SCH"
  CMD="python3 /root/code/scripts/pair/train_pair.py $A --batch-split ${BATCH_SPLIT:-4} --lr-adapter 1e-3 --workers 12"
elif [ "$MODE" = pair512 ]; then  # paired stage 2 (scripts/pair/train_pair_s2.py): batch counts pairs
  SUB=pair512
  A="--hand-data $HD --obj-data $OD --val-hand-data $HD --val-obj-data $OD --hand-geo $Wd/geo/hand_*crop_geo_*.parquet \
    --obj-geo $Wd/meta/*_obj_geo_*.parquet --meta $Wd/meta/*_meta_*.parquet --mix-weights $MIX $SCH"
  INIT=""  # INIT_HAND / INIT_OBJ: S3 URIs of single-part shape512 LoRAs to warm-start the slots
  [ -n "${INIT_HAND:-}" ] && { aws s3 cp --quiet $INIT_HAND $Wd/init_hand.pt; INIT="$INIT --init-hand-lora $Wd/init_hand.pt"; }
  [ -n "${INIT_OBJ:-}" ] && { aws s3 cp --quiet $INIT_OBJ $Wd/init_obj.pt; INIT="$INIT --init-obj-lora $Wd/init_obj.pt"; }
  CMD="python3 /root/code/scripts/pair/train_pair_s2.py $A $INIT --batch ${BATCH:-16} --batch-split ${BATCH_SPLIT:-8} \
    --save-every ${SAVE_EVERY:-1000} --workers 12"
else
  SUB=shape512_$PART; D=$HD; [ "$PART" = obj ] && D=$OD
  CMD="python3 /root/code/scripts/b0/train_b0.py --stage shape512 --data $D --mix-weights $MIX $SCH \
    --batch 16 --batch-split 4 --save-every 1000 --workers 12"
fi
cd $PX
if [ -n "${SMOKE:-}" ]; then  # G2: 100 steps, stop, resume to 200 (checkpoint every 50), schedule + mixture logged
  $CMD --out $OUT/$SUB --steps 100 --save-every 50 --log-every 10 --run-name ${RUN_NAME:-m3_smoke_$SUB} \
    $( [ "$MODE" != s2 ] && echo "--val-every 50" ) ${TRAIN_ARGS:-}
  ls $OUT/$SUB/ckpts
  $CMD --out $OUT/$SUB --steps 200 --save-every 50 --log-every 10 --resume --run-name ${RUN_NAME:-m3_smoke_$SUB} \
    $( [ "$MODE" != s2 ] && echo "--val-every 50" ) ${TRAIN_ARGS:-} 2>&1 | tee $OUT/${SUB}_resume.log
  grep -q "Loading checkpoint from step 100... Done" $OUT/${SUB}_resume.log || { echo "G2 FAIL: no resume from step 100"; exit 1; }
  grep -q "Step: 200/200" $OUT/${SUB}_resume.log || { echo "G2 FAIL: resumed run did not reach 200"; exit 1; }
  exit 0
fi
aws s3 sync --quiet $J/out/$SUB $OUT/$SUB || true
$CMD --out $OUT/$SUB --steps $STEPS --resume --wandb --run-name ${RUN_NAME:-m3_$SUB} ${TRAIN_ARGS:-}
ls -la $OUT/$SUB
(cd $OUT/$SUB && [ -d wandb ] && timeout 1800 wandb sync --yes) || echo "wandb catch-up sync failed (non-fatal)"
