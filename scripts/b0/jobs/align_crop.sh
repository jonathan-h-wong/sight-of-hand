# Oracle transform bounds on per-part crop evals (scripts/b0/align_bound_crop.py). Env: MESH_DIRS (S3 prefixes of
# meshes/ dirs, space separated), MODES (cascade512,gt512).
set -ex
W=/workspace; i=0; D=""
for m in $MESH_DIRS; do
  mkdir -p $W/m$i; aws s3 sync --quiet $m $W/m$i --exclude "*" --include "*__cascade512__*" --include "*__gt512__*"
  D="$D $W/m$i"; i=$((i + 1))
done
cd $PX
python3 /root/code/scripts/b0/align_bound_crop.py --meshes $D --data /workspace/data --modes ${MODES:-cascade512,gt512} \
  --out $OUT/align_crop.csv
