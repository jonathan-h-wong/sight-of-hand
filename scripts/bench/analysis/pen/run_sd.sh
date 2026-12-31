#!/bin/bash
# one frame: download both meshes, sweep, delete
f() { sh=$1; k=$2; o=res2/$k.npy; [ -f $o ] && return
  P=s3://xray-hands/work/b0/jobs/ev_ix_ctrl2_$sh/out/eval_ixctrl2_learned/meshes/${k}
  d=m/$k; mkdir -p $d
  aws s3 cp --quiet ${P}__hand__ixctrl2_learned.ply $d/h.ply && aws s3 cp --quiet ${P}__obj__ixctrl2_learned.ply $d/o.ply && python sd_sweep.py $d/h.ply $d/o.ply $o 2>>err.log
  rm -rf $d; }
export -f f; mkdir -p res2
cat $1 | xargs -P 3 -n 2 bash -c 'f "$0" "$1"'
echo ALLDONE; ls res | wc -l
