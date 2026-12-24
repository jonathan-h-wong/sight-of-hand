#!/usr/bin/env bash
# The single M3 model (as the held-out benchmark: m3r_pair + M3 stage 2 + v2b registration head, learned depth, exchange
# on) on one in-the-wild frame packed as a one-sample dataset (PREFIX: shards/, index.parquet, meta_val.parquet,
# keys.txt; GT fields are placeholders, metrics meaningless), SEEDS samples, then MANO fits to each predicted hand.
set -ex
W=/workspace; J=s3://xray-hands/work/b0/jobs; P=${PREFIX:-work/wild/hallu_v1}
mkdir -p $W/lora $W/in
aws s3 cp --quiet $J/m3r_pair/out/pair/ckpts/denoiser_ema0.999_step0030000.pt $W/lora/PAIR.pt
aws s3 cp --quiet $J/m3r_hand_512/out/shape512_hand/lora_final_ema0.999.pt $W/lora/H.pt
aws s3 cp --quiet $J/m3r_obj_512/out/shape512_obj/lora_final_ema0.999.pt $W/lora/O.pt
aws s3 cp --quiet $J/rho_m3_v2b/out/rho/rho_head.pt $W/rho_head.pt
for f in meta_val.parquet keys.txt; do aws s3 cp --quiet s3://xray-hands/$P/$f $W/in/$f; done
cd $PX
python3 /root/code/scripts/pair/eval_pair.py --meta $W/in/meta_val.parquet --keys $W/in/keys.txt --prefix $P \
  --pair $W/lora/PAIR.pt --lora-512-hand $W/lora/H.pt --lora-512-obj $W/lora/O.pt --obj-depth learned \
  --rho-head $W/rho_head.pt --row wild --seeds ${SEEDS:-0,1,2} --save-pts 4000 --save-every 1 --no-pen --out $OUT/eval
A=""
for f in $OUT/eval/meshes/*__hand__*.ply; do
  row=${f##*__hand__}; row=${row%.ply}; d=$W/runs/$row/meshes; mkdir -p $d
  cp $f $OUT/eval/meshes/*__obj__$row.ply $d/; A="$A --run $row=$W/runs/$row"
done
python3 /root/code/scripts/pair/fit_mano_pair.py $A --meta $W/in/meta_val.parquet --prefix $P --fits-only \
  --save-dir $OUT/fits --out $OUT/mano.csv
