# M2: synthetic hand–object data

Synthetic training data for the prompted amodal head and Pixal3D Stage 1/2. Hands and grasps come from GraspXL
and ForeHOI; objects are Objaverse. DexYCB is used **only** as an eval monitor, never for training.

The Embree-era scene sets (m2_scene_v1..v3), their orchestrators, the Cycles diagnostics, the domain-gap probes and
their figures are archived on branch `claude/m2-embree-archive`. That branch is kept for history and is not meant to
be merged.

## Pipeline

| step | script | notes |
|---|---|---|
| grasps | `graspxl_subset.py`, `forehoi_build.py` (+ `jobs/*.sh`) | split by object id; GraspXL E4 test objects excluded |
| assets | `objv_thumbs.py` → `objv_filter.py` | CLIP + mesh-stat filter over Objaverse GLBs → `s3://xray-hands/work/m2/objv_filter/` |
| hand textures | `bake_hand_textures.py` | MANO UV bakes; private bucket only (MANO licence) |
| scenes | `synth_scene_build.py` (+ `cycles_worker.py`, `scene_render.py`) | per clip: scene, camera, occluder, Embree-raycast GT masks, render (`--renderer embree\|cycles`) |
| prompts | `jobs/insid3_m2.sh` (`prep_prompted_m2.py`) | INSID3 5-shot refs per clip |
| head | `jobs/train_prompted_m2.sh` | frozen DINOv3 + prompted amodal head |
| boxes, Stage 1/2 | `jobs/orchestrate_m2s12.sh` (`predict_boxes_m2.py`, `make_boxes_m2.py`) | deployed-head boxes → encode → Stage 1/2 |
| eval | `jobs/orchestrate_m2eval.sh`, `camera_match.py` | DexYCB box test, top-down vs frontal split |
| generated assets | `trellis_catalog.py` → `trellis_assets.py` (`jobs/trellis_assets.sh`) | text → SDXL image → TRELLIS.2 PBR GLB; 202 objects in 49 look-alike groups; single-object image selection + mesh-piece check → `s3://xray-hands/work/m2/trellis_v1/` |
| sensor look | `sensor_aug.py` | blur, exposure / white balance, shot + read noise, tone curve, vignetting, resolution loss, JPEG |

## Infinigen rooms and DexYCB twins

- `infinigen_tabletop.py`: tabletop spots and GLB import inside an Infinigen 2.0 room (`pip install infinigen==1.27.0`).
- `twin_dexycb.py --ig-specs` + `infinigen_twin.py`: re-stage DexYCB hand/object/camera in an Infinigen room. The tag
  frame is placed rigidly on a table spot, filtered Objaverse clutter is scattered without occluding the hand or
  object, office panels go on the actual ceiling, and exposure is matched on the hand mask.
- `jobs/infinigen_twins.sh`: rooms, filter, twins and eval on one pod.

## Infinigen training set (ig1)

- `jobs/infinigen_rooms.sh` (CPU pod): 160 train rooms (seeds 2000+) → `s3://xray-hands/work/m2/infinigen/rooms_v1/train/`;
  val reuses the 24 twin rooms (`.../val/`), so train and val rooms are disjoint.
- `synth_scene_build.py --renderer infinigen --keep <objv scores>`: the same GraspXL/ForeHOI scenes, restricted to
  filter-kept objects (1,967 train / 114 val clips). Each Blender worker (`cycles_worker.py --room`) opens a room and
  switches room every 6 clips. It moves the scene rigidly onto a free tabletop (the camera moves too, so the masks are
  unchanged), adds ceiling panels and filtered clutter from the clip's split, and exposes for a random hand luma
  (0.27–0.55). The scene's own table is not rendered.
- `jobs/infinigen_scene.sh` (GPU render) and `jobs/orchestrate_m2ig.sh` (build → merge → INSID3 → `m2v0_ig1` head)
  → `s3://xray-hands/train/m2_scene_ig1`.

## Key results

Box IoU with INSID3 prompts on DexYCB box-test val (hand / object), top-down cameras = no person in view:

| head | trained on | all | top-down | frontal |
|---|---|---|---|---|
| real (`prompted_amodal_v2`) | DexYCB train | 0.808 / 0.782 | 0.826 / 0.822 | 0.794 / 0.751 |
| embree_v3 | Embree renders | 0.695 / 0.645 | 0.714 / 0.668 | 0.680 / 0.627 |
| ig1 | Infinigen rooms (Cycles) | 0.685 / 0.620 | 0.680 / 0.620 | 0.688 / 0.621 |
| ig1, no dup frames | same, `DROP_DUP` | 0.705 / 0.624 | 0.708 / 0.636 | 0.703 / 0.614 |
| ig2 | GraspXL tabletop, 21 % far hands, `--prompt-reg 0.5` | 0.695 / 0.582 | 0.720 / 0.572 | 0.676 / 0.589 |
| ig2s | ig2 data + `BND=2 CMPL=1` (boundary, one-blob losses) | 0.679 / 0.594 | — / 0.596 | — / 0.592 |

- Deployed crops pad boxes 1.5x. At that padding the ig1 hand crop contains the GT hand box as often as the real
  head's (0.94; 0.98 top-down), at a 13 % wider crop. Objects lag (0.83 vs 0.91): about 19 % of frames merge a
  neighbouring object or miss (`head_agreement.py`).
- Cause found: the `--p-dup` augmentation (a second copy of the held object) makes INSID3 mark both copies, so 64 %
  of those frames get a bad object prompt (19 % otherwise, 22 % on real) and the head learns to ignore the prompt
  (`synth_prompt_quality.py`). `DROP_DUP` in `jobs/train_prompted_m2.sh` (and `PDUP=0` for ig2 renders) removes it,
  but only helps a little: hand +0.02, object disagreement 19 % -> 16 %, object IoU with a good prompt 0.73 -> 0.75
  (real head 0.91). The duplicates were a minor cause.
- ig2: 97.5 % of ig1 frames had the hand touching the object, and ig1 scored 0.26 object IoU when the hand was
  > 1.5 hand sizes away (real 0.79). With far-hand frames (`--p-far`) and the object prompt term, ig2 is flat over
  distance (0.55-0.59), and its 1.5x object crop holds the GT box in 0.92 of frames (real 0.91; top-down 0.96 vs
  0.93), at crops 1.10x wider (median). It still merges look-alike neighbours on real tables (the term is near zero
  on renders, where that never happens), and with a bad INSID3 prompt it follows it (0.33 vs 0.48).
- ig2s: the boundary (signed distance) and one-blob (mass spread beyond the GT's) losses on the object channel change
  nothing on DexYCB (object 0.594 / cov15 0.917 vs ig2 0.582 / 0.917): they act only on render mistakes, and renders
  have no look-alikes. Stricter box rules at eval (`_g`: components touching the prompt; `_one`: the single best one)
  raise object IoU by 0.02-0.04 for the synthetic heads but cost coverage (`_one` cov15 0.82): the default rule stays.
- Two-pass INSID3 (`../insid3/two_pass.py`: INSID3 again on a crop 1.5x its first box, references cropped alike):
  masks sharpen (hand mask IoU 0.52 -> 0.63, object 0.61 -> 0.64) but INSID3 alone with 1.5x padding still covers
  the amodal object box in 0.76 of frames (real head 0.90), so it does not replace the head; as head prompts it adds
  <= 0.025 object IoU and no coverage.
- Generated assets (pilot, `figs/trellis_pilot_sheet.jpg`): from a clean single-object image TRELLIS.2 gives
  convincing materials (glaze, wax, translucent plastic) and wrapped labels (garbled text); about 13 / 20 were usable.
  Failures all came from the image, not TRELLIS: piles (bowls), pairs (cans, jars), extras (brush, batteries), open
  packaging. `trellis_assets.py` now asks for one closed object, draws 4 candidates and keeps one whose background
  removal shows one object (or one dominant object, extras cut away), and flags meshes that split into pieces. On
  the pilot images the check rejects all 6 bad ones and keeps all 6 good ones tested. Touching look-alikes form one
  component and pass the image check: the prompts are the guard there. The gated Hub weights TRELLIS.2 names are
  replaced (DINOv3 converted from the official checkpoint, tested; BiRefNet for RMBG-2.0).
- The real head was trained on the same 20 YCB objects, cameras and rooms as this val set, so its object score is
  partly in-distribution.
- `figs/infinigen_twins_ceiling_eval.txt`: twinned DexYCB frames (real vs HDRI vs Infinigen twin).
  `figs/stage1_twin_eval.txt`: Stage 1 on twin crops. `figs/domain_gap_probes_eval.txt`: appearance probes.
- Image figures (panels, contact sheets, previews) are kept on branch `claude/determined-faraday-6zvqq2` under
  `scripts/m2/figs/`, not on the main line: they show DexYCB frames and MANO renders.

## Grasps without RaiSim: GraspKit trial

[GraspKit](https://github.com/openrobokit/graspkit) (MIT, pinned 0cdfce2) replaces the GraspXL policy. It runs a Warp grasp
optimiser (force closure, contact, penetration against object and table, hand-up prior), plans approach -> grasp -> lift,
and checks each grasp in ManiSkill/SAPIEN with a lift test and sideways pushes. The hand is robokit's 16-joint MANO URDF.
- `graspkit_prep.py` (CPU): keeps the main object (drops second objects from multi-object images), scales it to real size,
  keeps the upright pose when statically stable (else the most likely resting pose), and runs CoACD.
- `graspkit_trial.py` + `jobs/graspkit_trial.sh` (GPU pod, `NVIDIA_DRIVER_CAPABILITIES=all` for Vulkan). Three changes
  from GraspKit's MANO tabletop setup: add contact points (its config lacks them and its filter asserts), add a 15 cm
  post-grasp lift (its planner has none, so nothing passes), and record per-link PhysX contact forces every step.
- `graspkit_to_mano.py`: closed-form URDF -> MANO parameters (links are MANO joints). Keypoint error is 1 mm mean, 7 mm max.
- `graspkit_viz.py`: contact sheets with the MANO mesh.

Pilot, 19 TRELLIS objects x 64 grasps (apple skipped: CoACD stalled). Optimisation took 92 s on an A40; the whole run took about 25 min including setup.
Grasps that pass the filter, the motion plan and the sim at real masses: 238/1216 with GraspKit's squeeze (2.0), 326/1216 with
squeeze 0.5. The rate is 6-48% per object, and every object gets some. Approaches cover 4-8 of 8 azimuth sectors and 5-85 deg elevation for most objects.
Contact forces: which links touch, and the force directions, come from the sim. Magnitudes do not reflect the load: the
total hand force while held is about 39 N at squeeze 0.5 for both 10 g and real masses, and about 125-220 N at squeeze 2.0. They are set by
how far the position-controlled fingers are driven into the object. Magnitude labels need a load-based solve (minimum
friction-cone forces holding the object's weight) on the simulated contacts. Outputs: s3://xray-hands/work/m2/graspkit_trial/.
