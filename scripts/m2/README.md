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

## Key results (`figs/`)

- `infinigen_twins_ceiling_eval.txt`: box IoU on 683 twinned DexYCB frames (real vs HDRI twin vs Infinigen
  variants). The real head scores 0.826/0.821 (hand/obj, top-down) on DexYCB and 0.776/0.774 on ceiling-lit twins.
  The Embree-trained heads score about 0.68/0.66 on DexYCB.
- `stage1_twin_eval.txt`: Stage 1 on twin crops.
- `domain_gap_probes*`: which appearance factor moves the real head.
- `objv_filter_{keep,drop,border}.jpg`: asset-filter contact sheets. 2,101 of 4,971 GLBs are kept.
