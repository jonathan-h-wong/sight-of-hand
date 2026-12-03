# Thick-shell copy of a box-crop encoding (scripts/b0/thicken_ss.py): every train shard (and val) is downloaded, its
# stage 1 latents rewritten as k-dilated shells, and re-uploaded to DEST with the same layout, a drop-in ENC for
# train.sh / train_pair.sh. Env: SRC, DEST, K (1), NSHARDS (3).
set -ex
W=/workspace
cd $PX
for t in $(seq -f "train_%g" 0 $((${NSHARDS:-3} - 1))) val; do
  rm -rf $W/b0; mkdir -p $W/b0
  aws s3 cp --quiet $SRC/$t.tar - | tar -xf - -C $W/b0
  s=$(ls $W/b0)
  python3 /root/code/scripts/b0/thicken_ss.py --root $W/b0/$s --k ${K:-1}
  cp $W/b0/$s/thicken.json $OUT/thicken_$t.json
  tar -cf $W/$t.tar -C $W/b0 $s && aws s3 cp --quiet $W/$t.tar $DEST/$t.tar && rm $W/$t.tar
done
for f in $(aws s3 ls $SRC/ | awk '/\.(parquet|json)$/{print $4}'); do aws s3 cp --quiet $SRC/$f $DEST/$f; done
