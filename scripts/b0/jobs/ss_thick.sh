# Thick-shell round trip through the stage 1 VAE (scripts/b0/ss_thick_roundtrip.py): hand and object box-crop val
# encodings (1024 latent coords only). Env: EH, EO, N (200).
set -ex
W=/workspace; T=s3://xray-hands/train/b0_dexycb_s0_v1
EH=${EH:-$T/encoded_box_hand_p15}; EO=${EO:-$T/encoded_box_obj}
mkdir -p $W/ch $W/co
aws s3 cp --quiet $EH/val.tar - | tar -xf - -C $W/ch --wildcards '*_1024_view/*'
aws s3 cp --quiet $EO/val.tar - | tar -xf - -C $W/co --wildcards '*_1024_view/*'
cd $PX
python3 /root/code/scripts/b0/ss_thick_roundtrip.py --enc hand=$W/ch/val obj=$W/co/val --n ${N:-200} --out $OUT/thick.csv
