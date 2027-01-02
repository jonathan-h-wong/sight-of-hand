#!/bin/bash
# M2 GraspKit set (gk1): does a sim-only set of GraspKit grasps on TRELLIS objects in Infinigen rooms transfer to real?
# Idempotent (job states from S3; re-run any time). Everything is GT on the synthetic side: amodal masks, depth, and
# GT boxes with the M2 head's measured jitter (make_boxes_m2.py); no INSID3, no prompted head.
#   0. assets     trellis_assets.sh shards m2_trellis_v1_s{0..3} (launched separately) -> work/m2/trellis_v1
#   1. grasps     graspkit_grasps.sh x GSHARDS: prep (CoACD, coverage check), GraspKit, clips -> work/m2/gk_v1
#   2. merge      clip indexes -> work/m2/gk_v1/clips (train clips subsampled to NTRAIN_CLIPS, val to NVAL_CLIPS)
#   3. render     infinigen_scene.sh GRASPS=gk, no truncated hands (--center), far-hand frames 15 % -> train/m2_scene_gk1
#   4. boxes      GT + jitter (make_boxes_m2.py --wh 640,480) -> work/m2/boxes_gk1
#   5. encode     hand / object box crops, pad 1.5, val + ESHARDS train shards
#   6. train      stage 1 paired from scratch (20K, adapter LR 1e-3) + stage 2 hand / obj 512 LoRAs from scratch (10K)
#   7. eval       DexYCB (monitor only, never trained on): eval_pair.sh rows gk_gtj (these weights) and ref_gtj (the
#                 DexYCB-trained reference), both on prep_v1 boxes (GT + jitter), oracle depth and matte
# Env: M (local log dir), DRY=1, ONCE=1, MIN_BALANCE (USD before step 6, 120), NB (train render parts, 6).
cd "$(dirname "$0")/../../.."
W=s3://xray-hands/work/b0/jobs; T=s3://xray-hands/work/m2/trellis_v1; G=s3://xray-hands/work/m2/gk_v1
D=s3://xray-hands/train/m2_scene_gk1; BX=s3://xray-hands/work/m2/boxes_gk1; PREP=s3://xray-hands/work/m2/prep_gk1
E=s3://xray-hands/work/m2/eval_dexycb_v2; EH=$D/encoded_box_hand_p15; EO=$D/encoded_box_obj_p15
GSHARDS=${GSHARDS:-4}; NB=${NB:-6}; ESHARDS=${ESHARDS:-4}; M=${M:-/tmp/m2orch}; mkdir -p $M
JIT=$W/m2ig2_prompted/out/jitter.json
state() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null; }
done_() { [ "$(state $1)" = DONE ]; }
have() { aws s3 ls $1 > /dev/null 2>&1; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $M/orchestrate_gk.log; }
balance() { python3 scripts/runpod/launch.py list | python3 -c "import json,sys; print(json.load(sys.stdin)['clientBalance'])"; }
submit() {  # name script gpu-list deadline disk [KEY=VAL...]; LIGHT=1: light bootstrap (no Pixal3D stack)
  local name=$1 js=$2 gpus=$3 dl=$4 disk=$5; shift 5
  [ -n "$(state $name)" ] && return 0
  [ -n "${DRY:-}" ] && { log "DRY submit $name on $gpus $*"; return 0; }
  IFS='|' read -ra GL <<< "$gpus"
  for g in "${GL[@]}"; do
    r=$( (if [ -n "${LIGHT:-}" ]; then export BOOT=scripts/runpod/light_gpu_bootstrap.sh; fi
          CLOUD=${CLOUD:-ALL} bash scripts/runpod/b0_submit.sh $name $js "$g" $dl $disk "$@") 2>&1)
    if echo "$r" | grep -q '"costPerHr"'; then
      echo SUBMITTED | aws s3 cp --quiet - $W/$name/status/STATE
      log "submitted $name on $g ($(echo "$r" | grep -o '"costPerHr": [0-9.]*'))"; return 0; fi
  done
  log "no capacity for $name; retry next round"; return 1
}
RENDER="NVIDIA L40S|NVIDIA RTX A6000|NVIDIA L40|NVIDIA A40|NVIDIA RTX 6000 Ada Generation"
BIGGPUS="NVIDIA A100-SXM4-80GB|NVIDIA A100 80GB PCIe|NVIDIA H100 80GB HBM3"
H100="NVIDIA H100 80GB HBM3|NVIDIA H200|NVIDIA H100 PCIe"
REF="PAIR=$W/pair_s0/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$W/hbox15_512/out/shape512/lora_final_ema0.999.pt \
LORA_512_OBJ=$W/c1box_512/out/shape512/lora_final_ema0.999.pt"
GK="PAIR=$W/m2gk_pair/out/pair/pair_final_ema0.999.pt LORA_512_HAND=$W/m2gk_hand_512/out/shape512/lora_final_ema0.999.pt \
LORA_512_OBJ=$W/m2gk_obj_512/out/shape512/lora_final_ema0.999.pt"
JOBS=""
while true; do
  # 1. grasps, once the TRELLIS shards are done
  TR=1; for s in 0 1 2 3; do done_ m2_trellis_v1_s$s || TR=""; done
  if [ -n "$TR" ]; then
    for i in $(seq 0 $((GSHARDS - 1))); do
      CUDA_VERSIONS=${GK_CUDA:-13.0,13.1,13.2} MIN_VCPU=${GK_VCPU:-16} MIN_MEM=${GK_MEM:-60} LIGHT=1 submit m2gk_grasps_$i scripts/m2/jobs/graspkit_grasps.sh "$RENDER|NVIDIA GeForce RTX 5090|NVIDIA GeForce RTX 4090|NVIDIA RTX A5000" 36000 150 \
        TRELLIS=$T DST=$G SHARD=$i NSHARDS=$GSHARDS NVIDIA_DRIVER_CAPABILITIES=all
    done
  fi
  GR=1; for i in $(seq 0 $((GSHARDS - 1))); do done_ m2gk_grasps_$i || GR=""; done
  # 2. merge the clip shards (train clips capped for a DexYCB-sized set: ~35K frames at 10 per clip)
  if [ -n "$GR" ] && ! have $G/clips/index.parquet; then
    t=$(mktemp -d)
    for i in $(seq 0 $((GSHARDS - 1))); do
      aws s3 cp --quiet $G/clips_$i/index.parquet $t/index_$i.parquet; aws s3 cp --quiet $G/clips_$i/clips.parquet $t/clips_$i.parquet
    done
    python3 - $t <<'PY' || { log "clip merge failed"; exit 1; }
import glob, os, sys, pandas as pd
t = sys.argv[1]
idx = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{t}/index_*.parquet"))])
cl = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{t}/clips_*.parquet"))])
keep = []
for s, n in (("train", int(os.environ.get("NTRAIN_CLIPS", 3600))), ("val", int(os.environ.get("NVAL_CLIPS", 360)))):
    c = idx.loc[idx.split == s, "clip"].drop_duplicates()
    # even per object: round-robin over objects so no object dominates
    g = idx[idx.split == s].drop_duplicates("clip")[["clip", "uid"]].sample(frac=1, random_state=0)
    g["r"] = g.groupby("uid").cumcount()
    keep += g.sort_values(["r", "uid"])["clip"].head(n).tolist()
    print(s, len(c), "clips ->", min(n, len(c)))
out = idx[idx["clip"].isin(set(keep))]
out.to_parquet(f"{t}/index.parquet", index=False); cl.to_parquet(f"{t}/clips_all.parquet", index=False)
print(out.groupby(["split", "kind"]).size().to_dict(), out.groupby("split").uid.nunique().to_dict())
PY
    for i in $(seq 0 $((GSHARDS - 1))); do aws s3 sync --quiet $G/clips_$i/clips $G/clips/clips; done
    aws s3 cp --quiet $t/clips_all.parquet $G/clips/clips.parquet && aws s3 cp --quiet $t/index.parquet $G/clips/index.parquet \
      && log "clips merged -> $G/clips"
    rm -rf "${t:?}"
  fi
  # 3. render
  if have $G/clips/index.parquet; then
    RA="--refs 0 --p-occ 0 --p-trunc 0 --center 0.35"
    for i in $(seq 0 $((NB - 1))); do
      MIN_VCPU=16 MIN_MEM=60 LIGHT=1 submit m2gk_build_train_$i scripts/m2/jobs/infinigen_scene.sh "$RENDER" 43200 150 \
        GRASPS=gk SRC=$G/clips GK_PREP=$G/prep DEST=$D SPLIT=train PART=$i/$NB TAG=tr$i WORKERS=6 PDUP=0 PFAR=0.15 "ARGS=$RA"
    done
    MIN_VCPU=16 MIN_MEM=60 LIGHT=1 submit m2gk_build_val scripts/m2/jobs/infinigen_scene.sh "$RENDER" 43200 150 \
      GRASPS=gk SRC=$G/clips GK_PREP=$G/prep DEST=$D SPLIT=val PART=0/1 TAG=va WORKERS=6 PDUP=0 PFAR=0.15 "ARGS=$RA"
  fi
  BU=1; for j in $(seq -f "m2gk_build_train_%g" 0 $((NB - 1))) m2gk_build_val; do done_ $j || BU=""; done
  if [ -n "$BU" ] && ! have $D/index.parquet; then
    PYTHONPATH=$PWD python3 scripts/m2/synth_scene_build.py --out $D --merge > $M/merge_gk.log 2>&1 && log "gk1 index merged" \
      || { log "gk1 merge failed"; tail -5 $M/merge_gk.log; exit 1; }
  fi
  # 4. GT + jitter boxes
  if have $D/index.parquet && ! have $BX/meta_val.parquet; then
    t=$(mktemp -d); aws s3 cp --quiet $D/index.parquet $t/index.parquet; aws s3 cp --quiet $JIT $t/jitter.json
    python3 scripts/m2/make_boxes_m2.py --index $t/index.parquet --jitter $t/jitter.json --wh 640,480 --out $t/bx \
      > $M/boxes_gk.log 2>&1 && aws s3 cp --quiet --recursive $t/bx $BX && log "boxes -> $BX" || { log "boxes failed"; exit 1; }
    rm -rf "${t:?}"
  fi
  # 5. encodes
  if have $BX/meta_val.parquet; then
    CA="--crop-pad 1.5 --prefix train/m2_scene_gk1 --crop-filters-only"
    for p in hand obj; do
      EN=$EH; [ $p = obj ] && EN=$EO
      submit m2gk_enc_${p}_val scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$EN CROP_BOXES=$BX SPLITS=val "CROP_ARGS=$CA"
      for i in $(seq 0 $((ESHARDS - 1))); do
        submit m2gk_enc_${p}_$i scripts/b0/jobs/encode.sh "$BIGGPUS" 21600 200 CROP=$p ENC=$EN CROP_BOXES=$BX SPLITS=train \
          SHARD=$i/$ESHARDS "CROP_ARGS=$CA" "TRAIN_ENC_ARGS=--res 512 --ss-from-dg"
      done
    done
  fi
  ENC=1; for p in hand obj; do for i in val $(seq 0 $((ESHARDS - 1))); do done_ m2gk_enc_${p}_$i || ENC=""; done; done
  if [ -n "$ENC" ] && ! have $PREP/obj_geo_val.parquet; then
    t=$(mktemp -d); aws s3 cp --quiet --recursive $EO $t/eo --exclude "*.tar" --exclude "*.json"
    python3 - $t/eo $t/p <<'PY' && aws s3 cp --quiet $BX/meta_train.parquet $t/p/ && aws s3 cp --quiet $BX/meta_val.parquet $t/p/ \
      && aws s3 cp --quiet --recursive $t/p $PREP && log "prep written to $PREP"
import glob, os, sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for s in ("train", "val"):
    fs = sorted(glob.glob(f"{src}/crop_geo_{s}*.parquet"))
    pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates("key").to_parquet(f"{dst}/obj_geo_{s}.parquet")
    print(s, len(fs))
PY
    rm -rf "${t:?}"
  fi
  # 6. training
  if [ -n "$ENC" ] && have $PREP/obj_geo_val.parquet; then
    if [ -z "$(state m2gk_pair)" ] || [ -z "$(state m2gk_hand_512)" ] || [ -z "$(state m2gk_obj_512)" ]; then
      b=$(balance); if python3 -c "import sys; sys.exit(0 if float('$b') >= float('${MIN_BALANCE:-120}') else 1)"; then
        submit m2gk_pair scripts/pair/jobs/train_pair.sh "$H100|NVIDIA A100-SXM4-80GB" 129600 300 EH=$EH EO=$EO PREP=$PREP \
          NSHARDS=$ESHARDS STEPS=20000 RUN_NAME=m2v0_gk1_pair_scene "BENCH_SPLITS=2 4 8" "TRAIN_ARGS=--workers 12 --lr-adapter 1e-3"
        for p in hand obj; do
          EN=$EH; [ $p = obj ] && EN=$EO
          submit m2gk_${p}_512 scripts/b0/jobs/train.sh "$H100" 43200 300 STAGE=shape512 STEPS=10000 ENC=$EN NSHARDS=$ESHARDS \
            RUN_NAME=m2v0_gk1_${p}_shape512_scene "TRAIN_ARGS=--batch 16 --batch-split 4 --save-every 1000 --workers 12"
        done
      else
        log "BLOCKED: RunPod balance \$$b < \$${MIN_BALANCE:-120} needed for stage 1 + stage 2"
      fi
    fi
  fi
  # 7. DexYCB eval (3 shards per row)
  COMMON="KEYS=$E/keys.txt OBJ_FROM_BOX=1 HAND_PAD=1.5"
  for i in 0 1 2; do  # the real-data reference on the same GT + jitter boxes runs at once
    submit m2ev_ref_gtj_$i scripts/pair/jobs/eval_pair.sh "$H100" 14400 150 ROW=ref_gtj PREP=$E/prepv1 $COMMON $REF \
      "EVAL_ARGS=--shard $i/3"
  done
  if done_ m2gk_pair && done_ m2gk_hand_512 && done_ m2gk_obj_512; then
    for i in 0 1 2; do
      submit m2ev_gk_gtj_$i scripts/pair/jobs/eval_pair.sh "$H100" 14400 150 ROW=gk_gtj PREP=$E/prepv1 $COMMON $GK \
        "EVAL_ARGS=--shard $i/3"
    done
  fi
  JOBS="$(seq -f "m2gk_grasps_%g" 0 $((GSHARDS - 1))) $(seq -f "m2gk_build_train_%g" 0 $((NB - 1))) m2gk_build_val
        m2gk_pair m2gk_hand_512 m2gk_obj_512 $(for p in hand obj; do for i in val $(seq 0 $((ESHARDS - 1))); do echo m2gk_enc_${p}_$i; done; done)
        m2ev_ref_gtj_0 m2ev_ref_gtj_1 m2ev_ref_gtj_2 m2ev_gk_gtj_0 m2ev_gk_gtj_1 m2ev_gk_gtj_2"
  for j in $JOBS m2_trellis_v1_s0 m2_trellis_v1_s1 m2_trellis_v1_s2 m2_trellis_v1_s3; do
    s=$(state $j); case "$s" in FAILED*|DEADLINE*) log "$j $s"; exit 1;; esac
  done
  EV=1; for i in 0 1 2; do done_ m2ev_gk_gtj_$i && done_ m2ev_ref_gtj_$i || EV=""; done
  [ -n "$EV" ] && { log "gk1 stage 1 / 2 trained and evaluated on DexYCB"; exit 0; }
  [ -n "${ONCE:-}" ] && exit 0
  sleep 300
done
