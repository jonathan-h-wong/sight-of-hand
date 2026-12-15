#!/usr/bin/env bash
# Submit a CPU job: pack this checkout, upload it with scripts/runpod/cpu_job_bootstrap.sh and the job script, start a
# RunPod CPU pod. Status/output in s3://xray-hands/work/b0/jobs/JOB/.
#   bash scripts/runpod/cpu_submit.sh JOB job.sh [INSTANCE (cpu3g-32-128)] [DEADLINE_S] [DISK_GB] [KEY=VALUE ...]
set -euo pipefail
JOB=$1; JS=$2; INST=${3:-cpu3g-32-128}; DL=${4:-43200}; DISK=${5:-50}; shift $(( $# < 5 ? $# : 5 ))
EXTRA=(); for kv in "$@"; do EXTRA+=(--env "$kv"); done
cd "$(dirname "$0")/../.."
J=s3://xray-hands/work/b0/jobs/$JOB; T=$(mktemp -d)
tar -czf $T/code.tgz --exclude=.git --exclude=__pycache__ --exclude=data --exclude=out .
aws s3 cp --quiet $T/code.tgz $J/code.tgz
aws s3 cp --quiet scripts/runpod/cpu_job_bootstrap.sh $J/bootstrap.sh
aws s3 cp --quiet "$JS" $J/job.sh
aws s3 rm --quiet --recursive $J/status || true
python3 scripts/runpod/launch.py cpu --name "cpu-$JOB" --cpu-instance $INST --disk $DISK --bootstrap $J/bootstrap.sh \
  --env JOB=$JOB --env DEADLINE_S=$DL "${EXTRA[@]}"
