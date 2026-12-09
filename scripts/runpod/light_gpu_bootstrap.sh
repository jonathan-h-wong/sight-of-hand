#!/usr/bin/env bash
# Light GPU job (no Pixal3D stack): same contract as b0_gpu_bootstrap.sh (status, sync, self-removal), but the job
# script installs what it needs itself. Env: AWS_*, JOB, DEADLINE_S.
# The job script s3://xray-hands/work/b0/jobs/$JOB/job.sh runs from the code checkout with $OUT = /workspace/out;
# $OUT and the status dir sync to s3://xray-hands/work/b0/jobs/$JOB/ every 2 minutes and at the end, and the pod
# removes itself on success, failure or deadline (default 12 h).
#   start: aws s3 cp s3://xray-hands/work/b0/jobs/$JOB/bootstrap.sh /b.sh && bash /b.sh
set -uo pipefail
J=s3://xray-hands/work/b0/jobs/$JOB
R=/workspace/run; mkdir -p $R/status /workspace/out && cd $R
export OUT=/workspace/out
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $R/status/pod.log; }
push() { aws s3 sync --quiet $R/status $J/status; aws s3 sync --quiet $OUT $J/out; }
die() {
  log "$1"; echo "$1" > $R/status/STATE; push
  if command -v runpodctl > /dev/null; then runpodctl remove pod "$RUNPOD_POD_ID"
  elif [ -n "${RUNPOD_API_KEY:-}" ]; then
    curl -s -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" https://api.runpod.io/graphql \
      -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}" > /dev/null
  fi
  sleep 300; kill 1
}
( sleep ${DEADLINE_S:-43200}; die "DEADLINE ${DEADLINE_S:-43200}s" ) &
( while true; do sleep 120; push; done ) &
log "start $JOB; $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); vCPU $(nproc); RAM $(free -g | awk '/Mem/{print $2}') GB"
echo RUNNING > $R/status/STATE; push
mkdir -p /root/code && aws s3 cp --quiet ${CODE_TGZ:-s3://xray-hands/work/b0/code/code_sight_of_hand.tar.gz} - | tar -xzf - -C /root/code || die FAILED_CODE
export PYTHONPATH=/root/code
log "code ok"; push
aws s3 cp --quiet $J/job.sh $R/job.sh || die FAILED_JOB_FETCH
cd /root/code && bash $R/job.sh > $R/status/job.log 2>&1 && die DONE || die FAILED
