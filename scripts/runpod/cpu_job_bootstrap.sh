#!/usr/bin/env bash
# Generic RunPod CPU job (scripts/runpod/cpu_submit.sh): fetch this repo's tarball and the job script, run it with
# OUT=/workspace/out, sync status (STATE, job.log) to s3://xray-hands/work/b0/jobs/$JOB/status every 2 min and out/ at the
# end. Removes the pod on success, stops it on failure; DEADLINE_S caps the run.
set -uo pipefail
J=s3://xray-hands/work/b0/jobs/$JOB; R=/workspace; mkdir -p $R/status $R/out && cd $R
export OUT=$R/out
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $R/status/pod.log; }
push() { aws s3 sync --quiet $R/status $J/status; }
finish() {
  log "$1"; echo "$1" > $R/status/STATE; aws s3 sync --quiet $R/out $J/out; push
  if command -v runpodctl > /dev/null; then
    if [ "$1" = DONE ]; then runpodctl remove pod "$RUNPOD_POD_ID"; else runpodctl stop pod "$RUNPOD_POD_ID"; fi
  elif [ -n "${RUNPOD_API_KEY:-}" ]; then
    local m; [ "$1" = DONE ] && m=podTerminate || m=podStop
    curl -s -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" https://api.runpod.io/graphql \
      -d "{\"query\":\"mutation { $m(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}" > /dev/null
  fi
  sleep infinity
}
log "start; vCPU $(nproc), mem $(free -g | awk '/Mem/{print $2}') GB"; echo RUNNING > $R/status/STATE; push
pip install -q numpy pandas pyarrow boto3 > $R/status/pip.log 2>&1 || finish FAILED
mkdir -p code && aws s3 cp --quiet $J/code.tgz - | tar -xzf - -C code || finish FAILED
aws s3 cp --quiet $J/job.sh $R/job.sh || finish FAILED
( while true; do sleep 120; push; done ) &
( sleep ${DEADLINE_S:-43200}; log "deadline"; echo FAILED_DEADLINE > $R/status/STATE; push; finish FAILED_DEADLINE ) &
cd code && PYTHONPATH=$R/code bash $R/job.sh > $R/status/job.log 2>&1 && finish DONE || finish FAILED
