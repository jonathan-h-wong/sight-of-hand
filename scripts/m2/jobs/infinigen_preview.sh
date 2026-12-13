# Infinigen-Indoors preview (light GPU pod, scripts/runpod/light_gpu_bootstrap.sh; a many-vCPU pod: scene solving is
# CPU-bound, one process per room). Generates single rooms (Infinigen 1.0 generate_indoors, BSD-3) in parallel, then
# renders Infinigen's own view plus DexYCB-style tabletop views with one YCB object as a scale/lighting reference
# (scripts/m2/infinigen_tabletop.py, Blender 4.2 Cycles on the GPU).
# Env: ROOMS (default 8 rooms), FAST=1 (fast_solve.gin: fewer solver steps; full solve took >2.5 h per room on 16-256
# vCPU pods), EXTRA_P (more gin overrides), PAR (parallel rooms), NCAMS (6), IG_REV (infinigen commit).
# Out: $OUT/previews/*.png, $OUT/gen_times.txt; scenes tarred to s3://xray-hands/work/m2/infinigen/scenes/.
set -ex
W=/workspace; S=$W/s
apt-get update -qq && apt-get install -y -qq wget cmake g++ libgles2-mesa-dev libglew-dev libglfw3-dev libglm-dev \
  zlib1g-dev libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 libsm6 libice6 libegl1 \
  xz-utils git libglib2.0-0 libgomp1 > /dev/null
pip install -q uv
git clone -q https://github.com/princeton-vl/infinigen $W/infinigen
git -C $W/infinigen checkout -q ${IG_REV:-3a33ea7191a9cece395eb572ee6136643b3c2a80}
git -C $W/infinigen submodule update --init --depth 1 src/infinigen/infinigen_gpl
# no shelf "nature trinkets": they can be procedural animals, which took >25 min each (irrelevant for tabletops)
sed -i '/elements.NatureShelfTrinketsFactory,/d' $W/infinigen/src/infinigen_examples/constraints/semantics.py
(cd $W/infinigen && uv venv -q --python 3.11 $W/igv && . $W/igv/bin/activate && \
  INFINIGEN_MINIMAL_INSTALL=True uv pip install -q -e ".[infinigen1]")
BV=4.2.23; curl -sL https://download.blender.org/release/Blender4.2/blender-$BV-linux-x64.tar.xz | tar -xJ -C $W
BL=$W/blender-$BV-linux-x64/blender
mkdir -p $S/ycb $OUT/previews
aws s3 cp --quiet s3://xray-hands/raw/dexycb/models.tar.gz - | tar -xzf - -C $S/ycb --wildcards '*textured_simple.obj*' '*texture_map.png'
YCB=$(dirname $(find $S/ycb -name textured_simple.obj | head -1))/..
ROOMS=${ROOMS:-"Kitchen DiningRoom Kitchen DiningRoom LivingRoom Kitchen DiningRoom Bedroom"}
gen() {  # i room
  local d=$W/ig/$(printf %02d $1)_$2 t0=$(date +%s)
  mkdir -p $d
  (cd $W/infinigen && . $W/igv/bin/activate && timeout ${GEN_TIMEOUT:-9000} python -m infinigen_examples.generate_indoors --seed $1 \
     --task coarse --output_folder $d/coarse -g ${FAST:+fast_solve.gin} singleroom.gin \
     -p compose_indoors.terrain_enabled=False "restrict_solving.restrict_parent_rooms=[\"$2\"]" $EXTRA_P) > $d/gen.log 2>&1
  local rc=$?
  echo "$(basename $d) exit $rc $(( $(date +%s) - t0 )) s" >> $OUT/gen_times.txt
  [ $rc = 0 ] || tail -5 $d/gen.log
}
export -f gen; export W OUT FAST EXTRA_P
mkdir -p $OUT/progress
( while true; do for d in $W/ig/*/; do [ -f $d/gen.log ] && tail -1 $d/gen.log | cut -c1-200 > $OUT/progress/$(basename $d).txt; done
  sleep 60; done ) &
i=0; for r in $ROOMS; do echo "$i $r"; i=$((i+1)); done | xargs -P ${PAR:-8} -L 1 bash -c 'gen $0 $1'
cat $OUT/gen_times.txt
ls $W/ig/*/coarse/scene.blend  # fails the job when no room was generated
for d in $W/ig/*/; do
  b=$d/coarse/scene.blend
  [ -f $b ] || { tail -20 $d/gen.log; continue; }
  $BL -b $b -P scripts/m2/infinigen_tabletop.py -- --out $OUT/previews --ycb $YCB --n-cams ${NCAMS:-6} \
    --seed $(basename $d | cut -c1-2) 2>&1 | grep -vE "^Fra:|Sample [0-9]" | tail -15
  tar -cf - -C $d coarse | aws s3 cp --quiet - s3://xray-hands/work/m2/infinigen/scenes/$(basename $d).tar
done
[ $(ls $OUT/previews | wc -l) -gt 0 ]
