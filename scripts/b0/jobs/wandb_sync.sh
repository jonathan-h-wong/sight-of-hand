# Upload W&B runs that never synced, from the copies of their wandb/ dirs in the jobs' S3 out/ (the pod mirrors $OUT).
# Env: JOBS="job[:stage] ..." (stage default: every out/<stage>/wandb of the job). --sync-all skips runs already synced.
set -ex
W=s3://xray-hands/work/b0/jobs
for js in $JOBS; do
  j=${js%%:*}; st=${js#*:}; [ "$st" = "$js" ] && st=""
  for d in $(aws s3 ls $W/$j/out/ | awk '/PRE/{print $2}' | tr -d /); do
    [ -n "$st" ] && [ "$d" != "$st" ] && continue
    aws s3 ls $W/$j/out/$d/wandb/ > /dev/null 2>&1 || continue
    mkdir -p /workspace/ws/$j/$d && aws s3 sync --quiet $W/$j/out/$d/wandb /workspace/ws/$j/$d/wandb
    (cd /workspace/ws/$j/$d && timeout 1800 wandb sync --sync-all) || echo "$j/$d: sync failed"
  done
done
