#!/usr/bin/env bash
cd /home/user/sight-of-hand; W=s3://xray-hands/work/b0/jobs; S=/tmp/claude-0/s/649528628455/scratchpad; E=/home/user/sight-of-hand-eval
st() { aws s3 cp --quiet $W/$1/status/STATE - 2>/dev/null || true; }
waitall() { while true; do ok=1; for j in "$@"; do case "$(st $j)" in DONE*|FAIL*|DEADLINE*) ;; *) ok="";; esac; done; [ -n "$ok" ] && return; sleep 120; done; }
fit() { n=$1; shift; [ -n "$(st $n)" ] && { echo "$n exists"; return; }; while true; do for g in "NVIDIA L40S" "NVIDIA RTX 6000 Ada Generation" "NVIDIA A40" "NVIDIA H100 80GB HBM3"; do r=$(bash scripts/runpod/b0_submit.sh $n scripts/pair/jobs/fit_mano_pair.sh "$g" 7200 100 "$@" 2>&1); echo "$r" | grep -q '"id"' && { echo "$n on $g"; return; }; done; sleep 120; done; }
D="avg_dex_0 avg_dex_1 avg_dex_2 avg_dex_3 avg_dex_4 avg_dex_5"
waitall $D; for j in $D; do echo "$j $(st $j)"; done
R=""; for j in $D; do R="$R m3avg_learned=$j/out/eval_m3avg_learned"; done
fit avg_dex_mano "RUNS=${R# }" PREP=s3://xray-hands/work/bench/lcd_v1/prep_as_val "FIT_ARGS=--fits-only"
for d in oakink ho3d hoi4d arctic; do
  J3="m3avg_${d}_0 m3avg_${d}_1 m3avg_${d}_2"; waitall $J3; for j in $J3; do echo "$j $(st $j)"; done
  R=""; for j in $J3; do R="$R m3v2=$j/out/eval_${d}_learned"; done
  fit m3avg_mano_$d "RUNS=${R# }" PREP=s3://xray-hands/work/m3/boxes_${d}_v1 "FIT_ARGS=--prefix train/m3_${d}_v1 --fits-only"
done
# DexYCB scoring
waitall avg_dex_mano; echo "dex fit $(st avg_dex_mano)"
L=$S/lcd_m3; mkdir -p $L/raw/am $L/raw/af
for j in $D; do aws s3 sync --quiet $W/$j/out/eval_m3avg_learned/meshes $L/raw/am; done
aws s3 sync --quiet $W/avg_dex_mano/out/fits $L/raw/af
cd $E; python3 scripts/bench/ours/convert.py --gt $L/gt.npz --meshes $L/raw/am --fits $L/raw/af --row m3avg_learned --out $L/preds 2>&1 | tail -1
rm -rf $L/raw/am $L/raw/af $L/preds/m3avg_learned_raw
python3 scripts/bench/score.py --gt $L/gt.npz --pred avg=$L/preds/m3avg_learned --out $L/scores_avg 2>&1 | grep scored; rm -rf $L/preds/m3avg_learned; echo DEX_DONE
# M3 sets
for d in oakink ho3d hoi4d arctic; do
  waitall m3avg_mano_$d; echo "$d fit $(st m3avg_mano_$d)"
  cd $S; rm -rf hb2/$d/raw hb2/$d/preds/m3v2_learned hb2/$d/preds/m3v2_learned_raw
  ./score_hb2.sh $d m3v2_learned m3avg m3avg_mano 2>&1 | tail -1
  rm -rf hb2/$d/preds/m3v2_learned_raw
  (cd $E && python3 scripts/bench/score.py --gt $S/hb2/$d/gt.npz --pred avg=$S/hb2/$d/preds/m3v2_learned --out $S/hb2/$d/scores_avg 2>&1 | grep scored)
  rm -rf hb2/$d/preds/m3v2_learned hb2/$d/raw; echo "${d}_DONE"
done
echo AVG_DONE
