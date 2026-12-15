# M3 ("everything") full training run: plan

Status: **plan, awaiting approval.** Nothing has been run or spent.

## Goal

M3 is defined in the Research Overview (§7, "Training data: M1, M2, M3"):

- **Question:** what does all usable data buy?
- **Recipe:** pair_s0, the same as M1 and M2. Paired stage 1 trained from the base model, plus one stage 2 LoRA per
  part, also from the base model.
- **Data:** M2 synthetic + DexYCB + ARCTIC (other subjects) + GRAB renders + HO3D + HOI4D, all clean.
- **Evaluation:** the frozen, penetration-audited eval sets, scored like M1 and M2.

The overview also mentions an optional second checkpoint, "GraspXL pretraining then a small real-data mix". It is
listed under *Optional* below and not costed into the main plan.

## Training data

**Clean** means the `grounded_v1/original_pen2_gap2` contact frames (penetration ≤ 2 mm, gap ≤ 2 mm). Approach frames
are added from the penetration audit at about 30% of each set, as B0 does. Left hands are mirrored to right hands:
image, K and mesh, with triangle order reversed, as in the benchmark protocol. In two-hand frames, each contacting hand
is its own sample.

| source | clean hand-frames available | views to build (target) | status | held out |
|---|---|---|---|---|
| DexYCB s0 train | 7.8K (8 cameras) | 35K | **built and encoded** (`b0_dexycb_s0_v1`, pair_s0's data) | s0 val/test (E1) |
| M2 ForeHOI renders | n/a | 47K train | **built and encoded** (`m2_forehoi_v1`, p15) | GraspXL E4 objects |
| M2 Infinigen scenes | n/a | about 19K | ig2 build **running now** (your other session) | same |
| ARCTIC | 60.5K | about 25K (8 allocentric + egocentric cameras, stride ~10) | raw images in S3, **builder needed** | subject s05 entirely (E2) |
| HO3D v3 train | 19.1K | about 8K (stride 2–3; neighbouring frames nearly identical) | raw zip in S3, **builder needed** | evaluation split (S1) |
| HOI4D (7 rigid categories) | 42.6K | about 20K (stride 2) | raw zip in S3, **builder needed**; filter dim_ratio 0.9–1.1 | — |
| GRAB | 246K (mocap only, no images) | about 15K renders (about 12 frames per sequence, 1335 sequences) | **renders needed** through the M2 Cycles/Infinigen pipeline | — |
| OakInk | — | **never trained on** | | E3 |

That gives about 170K hand–object pairs, against 35K for M1. Splits are by subject or sequence, never by frame, and
each source keeps a small val split for per-source loss tracking.

## What gets reused and what is new

**Reused unchanged:**
- The encoder: `scripts/b0/encode_b0.py`. It is dataset-agnostic through `--prefix`, and a sample can carry its own
  mesh (`obj_v`/`obj_f`, the M2 convention).
- The stage 1 trainer `train_pair.py`, the stage 2 trainer `train.sh`, the bench orchestrator for E1, MANO fitting,
  and the RunPod job and bootstrap scripts.

**New code**, all under `scripts/m3/` unless noted:
1. **`build_arctic.py`, `build_ho3d.py`, `build_hoi4d.py`.**
   - Write `train/m3_<ds>_v1` shards in the M2 sample format: jpg, png label map, and an npz with hand_v, joints,
     the posed object mesh, K and side. The index holds the `sight_of_hand.b0.geometry` fields.
   - Modal and amodal masks are Embree ray casts (`sight_of_hand.amodal.raycast`).
   - Hand and object geometry come from the audited `hoiaudit` loaders, with their conventions already checked: the
     HO3D OpenGL axis flip, HOI4D's flat_hand_mean and XYZ Euler order, and ARCTIC's articulated object.
2. **A GRAB grasp source** in `scripts/m2/synth_scene_build.py`. GRAB frames are staged into the same scene and room
   renderer as M2. GRAB has the full SMPL-X body, so the forearm is real rather than missing.
3. **`make_boxes_m3.py`.** Training boxes are the GT box plus the empirical error of the deployed (v2) boxes, as
   pair_s0's training boxes were. No INSID3 run is needed on the new training sets.
4. **Mixture sampling** in `train_pair.py` and stage 2's `train.py`, with matching changes in the job scripts:
   - Several encoded roots, one per source, with per-source sampling weights.
   - Per-source val loss.
   - Proposed weights: DexYCB 0.20, ARCTIC 0.20, M2 0.25, HOI4D 0.15, HO3D 0.10, GRAB 0.10.
5. **`jobs/orchestrate_m3.sh`.** An idempotent chain like `orchestrate_m2s12.sh`: build → boxes → encode → train →
   eval, with a RunPod balance gate before training.
6. **E2 eval set.** ARCTIC s05 egocentric clean frames, from the same builder. Deployed boxes come from INSID3 plus the
   current prompted head (`prompted_amodal_v2`), and the GT is exported for the bench scorer.

## Training

| piece | M1 pair_s0 | M3 (proposed) |
|---|---|---|
| stage 1, paired, from base | 20K steps, 8 pairs/step, adapter LR 1e-3, about 24 h on H100 | **40K steps** (about 1.9 passes over 170K pairs), about 48 h on H100 |
| stage 2 hand / object (512), from base | 10K steps each, about 4.5 h | **20K steps each**, about 9 h, run in parallel with stage 1 |

Everything else is unchanged: rank 32, exchange every 4th block, CFG drop, crop pad 1.5, GT crop depth. Checkpoints
are saved every 1K steps and synced to S3. Pods resume from S3 if they restart.

## Evaluation

| set | what | how |
|---|---|---|
| E1 | DexYCB lcd_v1 (495 views) | existing bench orchestrator: F@2, Chamfer, contact F1, penetration, PA-MPJPE; next to M1 pair_s0 and M2 |
| E2 | ARCTIC s05 egocentric | new set (see above); same metrics |
| E4 | GraspXL held-out objects | M2's existing eval path |
| per-source val | velocity MSE per source | logged in training |
| E3 OakInk, E5 MOW | — | **not in this run**: OakInk needs its own builder. Proposed as a follow-up, using the same builder pattern |

## Gates (stop and report instead of spending more)

- **G0, builders:** a 50-sample smoke test per source, with overlays of the projected hand and object on the image.
  - For HO3D, modal-mask IoU against the released rendered segmentations must be at least 0.85.
  - The encoder's round-trip decode (P1) must be in line with DexYCB.
  - A source that fails is dropped from M3, not patched under time pressure.
- **G1, encodes:** skip rate under 5% per source, and per-source counts close to the targets.
- **G2, smoke training:** 200 steps on the full mixture. Every source is sampled, losses are finite, and the
  batch-split benchmark is recorded.
- **G3, midpoint:** at 20K stage 1 steps, compare per-source val and a 100-view E1 quick eval against pair_s0. You get
  a report and decide whether to continue to 40K.

## Cost and time

| step | GPU / pod | estimate |
|---|---|---|
| builders: ARCTIC, HO3D, HOI4D, plus the E2 set | 4 CPU pods, 6–10 h each | about $20 |
| GRAB renders, about 15K images | L40S, about 15 GPU-h | about $20 |
| encodes for about 90K new views × 2 parts | A100/H100, about 18 GPU-h | about $45 |
| stage 1, 40K steps | H100, about 48 h | about $145 |
| stage 2, 2 × 20K steps | H100, 2 × about 9 h | about $55 |
| eval: E1 bench (4 shards + MANO) and E2/E4 | H100 | about $55 |
| smoke tests and reruns (15%) | | about $50 |
| **total** | | **about $390** |

The cheaper variant keeps pair_s0's step counts (20K / 10K): about $260, at the risk of under-training on 5× the
data. Wall time is about 5 days: builders and smoke tests on day 1, renders and encodes on day 2, training on days 3–4,
eval on day 5.

**Blocker:** the RunPod balance is about $17 today, and an M2 ig2 build is spending from it. Builders and smoke tests
(G0–G2) fit in about $40. Training needs a top-up first; the orchestrator waits at the balance gate.

## Risks and things to verify

- **ARCTIC egocentric images:** check whether they are distorted. If so, undistort before cropping, or use the
  allocentric cameras only.
- **ARCTIC objects are articulated:** each frame ships its posed mesh, so the model sees a rigid object per frame. The
  second hand in the image is a distractor, as in real use.
- **HOI4D:** the RGB comes from video, so frames are decoded from it. The object scale mismatch (dim_ratio) is
  filtered.
- **GRAB renders are synthetic:** their realism is bounded by the M2 renderer, which is still being tuned (ig2).
- **Mixture weights are a guess.** Per-source val at G3 is where they get corrected.
- **The deployed box head stays at v2 (trained on DexYCB) for E1 and E2,** so E1 boxes are comparable with M1.
  Retraining the head on the M3 mixture is follow-up work.

## Decisions for you

1. **M2 component:** ForeHOI v1 plus ig2 once it finishes (recommended), or ForeHOI only, which would start sooner.
2. **Step counts:** 40K / 20K (recommended, about $390), or pair_s0's 20K / 10K (about $260).
3. **Mixture weights** as proposed, or your own.
4. **Eval scope:** E1 + E2 + E4 now and E3 OakInk later (recommended), or build E3 now (about +$20 and a day).
5. **Budget:** top up RunPod by about $400 before G2 finishes.

## Optional, not costed: M3b

Fine-tune the M2 checkpoint (`m2v0_pair_scene`) on a small real-only mix (DexYCB + ARCTIC + HO3D + HOI4D) for 10K
steps, at about $60 extra. This tests the "synthetic pretrain → real fine-tune" variant from the overview.
