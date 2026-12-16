# G2 smoke (docs/m3_training_plan.md): the mixed paired stage 1 and the object stage 2 (the obj_v mesh path), 100 steps,
# stop, resume to 200, on all four sources. Run by b0_gpu_bootstrap.sh; logs in out/.
set -ex -o pipefail
MODE=pair SMOKE=1 bash /root/code/scripts/m3/jobs/train_m3.sh 2>&1 | tee $OUT/smoke_pair.log
MODE=s2 PART=obj SMOKE=1 bash /root/code/scripts/m3/jobs/train_m3.sh 2>&1 | tee $OUT/smoke_s2_obj.log
