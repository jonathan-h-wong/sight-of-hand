# Infinigen 2.0 single rooms for the M2 Infinigen training set (synth_scene_build.py --renderer infinigen), on a CPU pod
# (scripts/runpod/cpu_submit.sh). Each room: `infinigen room_<kind> --seed S --save_blend` (scene only, no render),
# uploaded as s3://xray-hands/work/m2/infinigen/rooms_v1/<split>/<NNN>_<kind>.blend as soon as it is done (a rerun
# skips rooms already there). Train rooms take seeds 2000+; val uses the 24 twin rooms (seeds 1000-1023, rooms.tar),
# which no train scene ever uses.
# Env: N (rooms, 160), START (first index, 0), PAR (parallel rooms, vCPU / 4).
set -ex
W=/workspace; D=s3://xray-hands/work/m2/infinigen/rooms_v1
for i in 1 2 3; do
  apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 \
    libsm6 libice6 libegl1 libglib2.0-0 libgomp1 curl > /dev/null && break
  apt-get clean; rm -rf /var/lib/apt/lists/*; sleep 20; [ $i = 3 ] && exit 1
  m=$([ $i = 1 ] && echo http://mirrors.edge.kernel.org/ubuntu || echo http://mirror.math.princeton.edu/pub/ubuntu)
  sed -i -E "s#http://[a-z.]*(archive|security)\.ubuntu\.com/ubuntu/?#$m/#g; s#http://mirrors\.edge\.kernel\.org/ubuntu/#$m/#g" \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.list 2>/dev/null || true
done
pip install -q uv
uv venv -q --python 3.11 $W/igv && VIRTUAL_ENV=$W/igv uv pip install -q infinigen==1.27.0
NCPU=$(nproc); echo "vCPU $NCPU, mem $(free -g | awk '/Mem/{print $2}') GB"
# val: the twin rooms, re-uploaded one file per room
if ! aws s3 ls $D/val/ > /dev/null 2>&1; then
  aws s3 cp --quiet s3://xray-hands/work/m2/infinigen/twins/rooms.tar - | tar -xf - -C $W
  for f in $W/rooms/*/scene.blend; do aws s3 cp --quiet $f $D/val/$(basename $(dirname $f)).blend; done
  rm -rf $W/rooms
fi
# train: mostly kitchens / dining rooms (tables and counters at hand height), some living rooms, bedrooms, any room
kinds=(room_kitchen_rand room_diningroom_rand room_kitchen_rand room_livingroom_rand room_diningroom_rand
  room_kitchen_rand room_bedroom_rand room_diningroom_rand room_rand room_kitchen_rand)
aws s3 ls $D/train/ | awk '{print $4}' > $W/have.txt || true
for ((i = ${START:-0}; i < ${START:-0} + ${N:-160}; i++)); do
  n=$(printf %03d_%s $i ${kinds[$((i % 10))]}); grep -qx "$n.blend" $W/have.txt || echo "$i ${kinds[$((i % 10))]} $n"
done > $W/todo.txt
echo "$(wc -l < $W/todo.txt) rooms to make"
mkdir -p $W/rooms $OUT
xargs -P ${PAR:-$((NCPU / 4))} -L 1 bash -c 'd=$0/rooms/$3; t0=$(date +%s)
  timeout 2400 $0/igv/bin/infinigen $2 --seed $((2000 + $1)) --output $d --save_blend --cpu_threads 4 > $d.log 2>&1; rc=$?
  b=$(ls $d/scene.blend $d/*/scene.blend 2>/dev/null | head -1)
  if [ -n "$b" ] && aws s3 cp --quiet $b '"$D"'/train/$3.blend; then rm -rf $d; fi
  echo "$3 rc $rc $(( $(date +%s) - t0 ))s ${b:+ok}" | tee -a $OUT/room_times.txt' $W < $W/todo.txt || true
for f in $W/rooms/*.log; do grep -q "rc 0" <(grep "$(basename $f .log) rc" $OUT/room_times.txt) || tail -5 $f; done > $OUT/fail_tails.txt 2>&1 || true
echo "$(aws s3 ls $D/train/ | wc -l) train rooms, $(aws s3 ls $D/val/ | wc -l) val rooms"
