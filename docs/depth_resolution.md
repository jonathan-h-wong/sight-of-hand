# Test-time depth resolution: where does the hand–object depth ratio come from?

Every Sight of Hand number so far used ground-truth crop depth for both parts. A part's crop is fixed by its 2D box up
to its depth r, and a wrong r scales the part about the camera centre, so composition has one unknown: the ratio
rho = r_obj / r_hand. Five sources of rho were tested on the M3 held-out frames (HO3D, HOI4D, ARCTIC; 120 contact
frames, 103 common to every row), with the M3 final model and the hand kept at its GT depth.

No monocular source gets below about 4.5% median ratio error; contact between the reconstructed parts is the first cue
that can, and a learned head on the two latents is the follow-up (branch `claude/learned-registration`).

## Depth-ratio error

| Source | Median error | p90 | Notes |
|---|---|---|---|
| Object at hand depth (rho = 1) | 7.5% | 15.9% | baseline |
| Stock union pass, AABB of labelled cells | 4.9% | 19.4% | one stock-Pixal3D stage 1 pass, LoRAs off (label -1) |
| Registration (front surfaces, per ray) | 4.5% | 18.6% | batched stock-union + per-slot stage 1, exchange off |
| Molmo3 point depth (8 points per mask) | 4.6% | 13.5% | 3D boxes: 10.1%, worse than rho = 1 |
| Contact on GT shapes, best candidate | 0.23% | 1.0% | the cue's ceiling (perfect shapes) |
| Contact on GT shapes, candidate nearest the registration prior | 1.0% | 11.3% | bimodal: 42% within 1% |
| Contact on predicted shapes, candidate nearest the registration prior | 3.1% | 10.1% | 103 frames; 36% within 2% |
| Contact on predicted shapes, better candidate (oracle pick) | 2.2% | 8.1% | 46% within 2% |

Per set (median): registration 1.5% ARCTIC (distant cameras, rho near 1), 9.5% HO3D, 7.8% HOI4D. Molmo3's absolute
depths are off by 10% (HO3D) to 74% (ARCTIC telephoto views: the point prompt takes no field of view); its 3D boxes
are 17–51% too far.

Contact on predicted shapes by set (median, nearest-prior pick vs registration): HO3D 3.7% vs 9.5%, HOI4D 3.2% vs
7.8%, ARCTIC 1.4% vs 1.5%. Shapes are the M3 model's exchange-off samples, voxelised at 2 mm and hole-filled (the
predicted meshes are open shells, so the surface-normal version found no contact).

## What a 4.5% ratio error costs

Median over the 103 common frames, camera-frame millimetres:

| Object depth | Hand chamfer | Object chamfer | Hand+object F@5 | Object contact F@5 |
|---|---|---|---|---|
| GT (oracle) | 2.77 | 3.09 | 0.825 | 0.81 |
| Object at hand depth | 3.17 | 36.1 | 0.447 | 0.00 |
| Stock union pass | 3.00 | 23.7 | 0.461 | 0.04 |
| Registration | 2.88 | 24.4 | 0.486 | 0.01 |

At 60 cm, 4.5% is 2–3 cm: object shape is unaffected but placement, contact and the composed score collapse. With a
deployable depth the object chamfer is worse than HORT's (7–8 mm on HO3D and DexYCB), which learns placement end to end.

## Methods

- `eval_pair --obj-depth gt|hand|union|register` (`scripts/pair/eval_pair.py`): `union` labels the stock union
  occupancy's first run of cells per ray with the label map and takes the AABB-centre ratio; `register` scale-registers
  each slot's front surface to the stock union's along shared image rays (closed form: the median per-ray distance
  ratio is the part's scale). Part label -1 (`sight_of_hand/pair/gated_lora.py`) runs the stock model inside the paired
  one, so no second weight copy is loaded. Jobs: `scripts/m3/jobs/eval_m3val.sh OBJ_DEPTHS="hand union register"`.
- `scripts/m3/molmo_depth.py` (prep / run / score): Molmo3-8B 3D boxes (field of view from K) and point depth.
- `scripts/m3/contact_depth.py`: slide the object along its rays (scale about the camera centre); volumetric overlap
  (meshes voxelized at 2 mm, interiors filled: the decoded meshes are open double-walled shells, so normals cannot
  sign distances) and contact area; candidates are the first touch in front of and behind the overlapping range.

Spend: about $16 (three H100 eval runs, one L40S Molmo3 run).
