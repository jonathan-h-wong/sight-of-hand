# MANO fits to the paired evals' predicted hands (scripts/pair/fit_mano_pair.py). Env: RUNS ("row=job/evaldir[@meshrow] ..."
# under s3://xray-hands/work/b0/jobs, several jobs per row allowed), BATCH (32), FIT_ARGS (e.g. --fits-only).
set -ex
W=s3://xray-hands/work/b0/jobs; P=${PREP:-s3://xray-hands/work/joint/prep_v1}
aws s3 cp --quiet $P/meta_val.parquet /workspace/meta_val.parquet
A=""; declare -A seen
for r in $RUNS; do
  row=${r%%=*}; src=${r#*=}; d=/workspace/runs/$row; mkdir -p $d/meshes
  if [[ "$src" == *@* ]]; then  # job/evaldir@meshrow: only that row's meshes (eval dirs holding several rows)
    mr=${src#*@}; aws s3 sync --quiet $W/${src%@*}/meshes $d/meshes --exclude "*" --include "*__${mr}.ply"
  else aws s3 sync --quiet $W/$src/meshes $d/meshes; fi
  [ -n "${seen[$row]:-}" ] || { A="$A --run $row=$d"; seen[$row]=1; }
done
cd $PX
python3 /root/code/scripts/pair/fit_mano_pair.py $A --meta /workspace/meta_val.parquet --batch ${BATCH:-32} \
  --save-dir $OUT/fits --out $OUT/mano_pair.csv ${FIT_ARGS:-}
