# E2 eval set (ARCTIC s05, egocentric) on a CPU pod: s3://xray-hands/eval/m3_e2_arctic_s05_ego_v1/
set -ex
DS=arctic BUILD_ARGS="--e2 --val-stride 3 --out-prefix eval/m3_e2_arctic_s05_ego_v1 ${BUILD_ARGS:-}" bash scripts/m3/jobs/build.sh
