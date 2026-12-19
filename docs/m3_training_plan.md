# M3 ("everything") training run: plan, v2

Status: **plan, awaiting approval.** Nothing has been run or spent.

Changes from v1, after your review:
- **Real images only for now.** M2 is not yet shown to cross the sim-to-real gap, so it is deferred. GRAB renders come
  out of the same renderer, so they are deferred too. Both can join later as added sources (see "Adding sources
  later").
- **Pay as you go.** Training runs in chunks with a checkpoint and a check after each. Nothing beyond the next chunk is
  committed.

## Goal

M3 is defined in the Research Overview (§7): the pair_s0 recipe, trained on all usable clean data. This run is
**M3-real**: every real dataset with clean labels. It answers "what does more real data buy?". "Does synthetic data
add to it?" is then a later chunk, not a separate run from scratch.

## Training data (real only)

**Clean** means the `grounded_v1/original_pen2_gap2` contact frames, plus about 30% approach frames from the
penetration audit, as B0. Left hands are mirrored to right hands: image, K and mesh, with triangle order reversed.
In two-hand frames, each contacting hand is its own sample.

| source | clean hand-frames | views to build (target) | status | held out |
|---|---|---|---|---|
| DexYCB s0 train | 7.8K (8 cameras) | 35K | **built and encoded** (pair_s0's data) | s0 val/test (E1) |
| ARCTIC | 60.5K | about 25K (8 allocentric + egocentric cameras, stride ~10) | raw images in S3; **builder needed** | subject s05 entirely (E2) |
| HO3D v3 train | 19.1K | about 8K (stride 2–3) | raw zip in S3; **builder needed** | evaluation split (S1) |
| HOI4D (7 rigid categories) | 42.6K | about 20K (stride 2) | raw zip in S3; **builder needed**; filter dim_ratio 0.9–1.1 | — |
| OakInk | — | **never trained on** | | E3 |

That gives about 88K pairs, against 35K for M1. Splits are by subject or sequence, and each source keeps a small val
split for per-source loss tracking.

## New code (`scripts/m3/` unless noted)

1. **`build_arctic.py`, `build_ho3d.py`, `build_hoi4d.py`.**
   - Write `train/m3_<ds>_v1` shards in the sample format the encoder already reads: jpg, png label map, and an npz
     with hand_v, joints, the posed object mesh, K and side. The index holds the `sight_of_hand.b0.geometry` fields.
   - Masks are Embree ray casts.
   - Geometry comes from the audited `hoiaudit` loaders, with their conventions already checked.
2. **`make_boxes_m3.py`.** Training boxes are the GT box plus the empirical error of the deployed (v2) boxes, as
   pair_s0's were.
3. **Mixture sampling** in `train_pair.py` (stage 1) and `train_b0.py` (stage 2), plus the job scripts:
   - Several encoded roots with per-source weights, and per-source val loss.
   - Proposed weights: DexYCB 0.35, ARCTIC 0.30, HOI4D 0.20, HO3D 0.15.
4. **A constant learning-rate schedule for stage 1** (`--schedule wsd`).
   - Today's cosine is tied to the planned total (`--steps`), so a run can't be extended without the learning rate
     jumping back up.
   - The new schedule is warmup, then constant, then an optional short decay that runs only when you call a run done.
   - Stage 2 already trains at a fixed learning rate, so it needs no change.
5. **`jobs/orchestrate_m3.sh`.** An idempotent chain: build → boxes → encode, then one training chunk per call.
6. **E2 eval set.** ARCTIC s05 egocentric, from the same builder, with deployed boxes (INSID3 + `prompted_amodal_v2`)
   and the GT exported for the bench scorer.

## Pay-as-you-go training

The run is one stage 1 job and two stage 2 jobs. Each job is resumed chunk by chunk from its S3 checkpoint, which
holds the adapters, the EMA and the optimizer state. Both trainers already support `--resume`; extending a run means
resubmitting the same job with a larger `STEPS`.

| chunk | stage 1 (paired) | stage 2 (hand + object) | then you get |
|---|---|---|---|
| 1 | 0 → 10K steps, about 12 H100-h | 0 → 5K each, about 2 × 2.3 h | per-source val loss and a quick E1 (100 views, EMA weights) next to pair_s0 at 10K |
| 2 | → 20K | → 10K | the same, plus full E1 at pair_s0's step counts for a like-for-like comparison |
| 3+ | +10K per chunk | +5K | the same report |
| final | optional decay: 2K steps at a falling learning rate | — | full E1 + E2 + E4 |

Each chunk ends in a report, and nothing runs until you say go. Checkpoints are written every 1K steps, so a stopped
or restarted pod loses at most about an hour.

## Adding sources later (M2, GRAB, anything else)

After any chunk, a new source can join the mixture: build it, encode it, add it with a weight, and resume. Comparing
against the same checkpoint continued *without* the new source measures what the source adds. That is cheaper and
cleaner than a second run from scratch. M2 ForeHOI is already encoded, so adding it costs only the training steps.

## Gates (stop and report)

- **G0, builders:** a 50-sample smoke test per source, with projected hand and object overlays.
  - For HO3D, modal-mask IoU against the released segmentations must be at least 0.85.
  - The encoder's round-trip decode must be in line with DexYCB.
  - A failing source is dropped, not patched under time pressure.
- **G1, encodes:** skip rate under 5% per source.
- **G2, smoke training:** 200 steps on the mixture. Every source is sampled, losses are finite, and the resume test
  passes: stop at 100, resume, and confirm the learning rate and loss carry on.
- **After every chunk:** report, then wait for your go.

## Cost

| step | estimate |
|---|---|
| builders: ARCTIC, HO3D, HOI4D, plus the E2 set (CPU pods) | about $20 |
| encodes, about 53K new views × 2 parts (A100/H100, about 10 GPU-h) | about $25 |
| G2 smoke training | about $5 |
| **committed up front** | **about $50** |
| each chunk: 10K stage 1 + 2 × 5K stage 2 + quick eval | about $60 |
| final: decay + full E1/E2/E4 | about $60 |

Two chunks reach pair_s0's step counts, for about $50 + 2 × $60 = **$170** so far. Each further chunk is about $60.

The RunPod balance is about $17, and the M2 ig2 build is drawing on it. The $50 data phase needs a small top-up, and
each chunk is gated on the balance.

## Risks and things to verify

- **ARCTIC egocentric images:** check whether they are distorted. If so, undistort, or train on allocentric views
  only.
- **ARCTIC objects are articulated:** each frame ships its posed mesh, so the model sees a rigid object per frame.
- **HOI4D:** the RGB comes from video, so frames are decoded from it; the object scale mismatch is filtered.
- **Mixture weights are a first guess,** checked against per-source val after chunk 1 and adjustable between chunks.
- **The deployed box head stays at v2 for eval,** so E1 boxes are comparable with M1.

## Decisions for you

1. Approve the real-only source list: DexYCB, ARCTIC, HO3D, HOI4D.
2. Mixture weights as proposed, or your own.
3. Eval: quick E1 after each chunk, with full E1 + E2 + E4 at the end (OakInk later), or another scope.
4. Go ahead with the about $50 data phase, which ends at G2. Training chunks follow one approval at a time.

## Data phase log (approved; written as it runs)

| | builder | selected | built | builder skips | G0 (labels vs released masks) |
|---|---|---|---|---|---|
| HO3D v3 train | `build_ho3d.py` | 8,240 | 8,167 (train 7,667 / val 500) | 0.9% (hand not visible) | modal IoU vs HO3D rendered segmentations: hand 0.98, object 0.97 (40 frames) |
| HOI4D rigid, dim_ratio 0.9-1.1 | `build_hoi4d.py` | 17,146 | 17,122 (train 16,758 / val 364) | 0.1% | vs HOI4D human 2D masks: object IoU 0.81, hand precision 0.95 (their hand mask includes the forearm, so hand IoU is not meaningful; 11 frames) |
| ARCTIC s01-s04, s06-s10 (s10 = val) | `build_arctic.py` | 24,235 | 22,577 (train 21,556 / val 1,021) | 6.8%: the drawn view does not see the target hand (hidden by the other hand / body or out of frame); correct behaviour, above the 5% G1 line as written | overlays (no released masks): allocentric and egocentric (undistorted) views align |
| E2: ARCTIC s05 egocentric (eval only) | `build_arctic.py --e2` | 2,783 | 2,395 test | 13.9% (same cause; egocentric) | as ARCTIC |

Encode ("outside cube" = the part leaves its jittered box crop): HO3D hand 6-8%, object 11%; DexYCB's own box-crop
encodes drop 9% (hand) and 11% (object) the same way, so this is the jitter design, not a data problem.

Findings while building:
- ARCTIC `meta/object_vtemplates/<obj>/parts.json` holds a part id per vertex, **0 = top** (the hinged part; its
  vertices match `top.obj`), 1 = bottom. `sight-of-hand-eval` `hoiaudit/sources/arctic.py` reads it as a bool top flag,
  i.e. inverted: for any frame with a non-zero hinge angle the eval rotates the *base* instead of the lid, so ARCTIC
  penetration / contact / grounding numbers for opened articulated objects are computed on a wrong mesh (frames at
  angle ~0 are unaffected). The M3 builder uses the correct convention; its frame *selection* still comes from the
  grounded table, so some ARCTIC "contact" frames may not be in contact (the samples themselves are correct images +
  meshes). Worth fixing in the eval repo and re-running the ARCTIC audit.
- RunPod plan limits: 64 concurrent CPU vCPUs and 8 concurrent GPUs (3 are taken by the M2 ig2 build pods), so encodes
  run 5 at a time and a training chunk (3 GPUs) fits alongside them.

G2 (smoke, resume across a chunk boundary):
- Stage 1 pair (all four sources, mixture 0.35/0.30/0.20/0.15): 61,860 train pairs (dexycb 24,636, arctic 17,768,
  ho3d 6,013, hoi4d 13,443), 3,982 held-out. Resume loads step 100 and reaches 200; held-out loss continuous and
  falling (hand t0.8 0.143 -> 0.118 -> 0.109; obj 0.082 -> 0.066). ~870 steps/h at batch-split 4 on H100 (~12 h / 10K).
- Stage 2 obj (shape512, 77,303 samples): resume loads step 100 and reaches 200, loss level unchanged across the
  boundary (mean of last 20 steps before 0.416, first 20 after 0.441, last 20 after 0.430; per-step noise 0.39-0.59).
  ~1,750 steps/h (~3 h / 5K).
- Two pre-existing `train_b0.py` resume bugs fixed on the way (LoRA-only checkpoints tripped the per-block proj_linear
  fill; `patch_partial_load` recursed through `lora.load_lora`). The first smoke also falsely reported success because
  `tee` hid the exit status; jobs now run with pipefail and grep for the resume and final-step lines.
- Data phase spend ~$37 on RunPod. Per chunk estimate at H100 $4.39/h: pair ~$53 + stage 2 hand/obj ~$26 = ~$80
  (above the ~$60 first estimated, which assumed A100 for stage 2).

### Deployed-box check: frozen `prompted_amodal_v2` (DexYCB-trained) on the M3 datasets

`scripts/m3/prep_head_check.py` (904 query frames, per-dataset INSID3 references, amodal masks ray-cast from each
sample's meshes) → `jobs/head_check.sh` (INSID3 5-shot → head → box at p=0.3) → `analyze_head_check.py`.
Report: `s3://xray-hands/work/b0/jobs/m3_head_check/out/report.md`. Cost ~$2.6 (A100 PCIe, ~70 min).

| set | hand box IoU | hand cov@1.2 | obj box IoU | obj cov@1.2 | n |
|---|---|---|---|---|---|
| DexYCB val (reference) | 0.81 | 0.88 | 0.78 | 0.83 | 727 |
| HO3D | 0.75 | 0.81 | 0.87 | 0.92 | 215 |
| HOI4D | 0.51 | 0.87 | 0.55 | 0.55 | 112 |
| ARCTIC (allocentric + ego) | 0.15 | 0.38 | 0.46 | 0.45 | 300 |
| E2 (ARCTIC s05 ego) | 0.29 | 0.81 | 0.84 | 0.79 | 277 |

- HO3D transfers (single hand, close-up, like DexYCB).
- Bimanual frames fail on the hand: INSID3's "hand" class has no notion of *which* hand, and the head has no input that
  says which one is the target. E2 boxes are ~1.8x too large (median log-scale +0.6: both hands in one box);
  allocentric ARCTIC often boxes the other hand. This is a pipeline design gap, not only domain shift.
- HOI4D hand: INSID3 includes the forearm (egocentric), the head keeps it (boxes ~1.2x too large). HOI4D object:
  INSID3 with category-level references is weak (box IoU 0.53, 7% empty).
- ARCTIC allocentric object: INSID3 is fine (0.74-0.80) but the head makes it worse (0.46): small, far subjects
  unlike DexYCB close-ups (small-object half 0.39, large half 0.52).
- Consequence for M3 as planned: training boxes jittered with DexYCB error understate deployed error on ARCTIC/HOI4D
  by a wide margin (far-miss rate 0.8% DexYCB vs 30-81% hands on HOI4D/ARCTIC/E2), and E2 with deployed boxes would
  mostly measure the box failure. Retraining the head on all four datasets needs a target-hand definition first.

### Frozen localizers instead of a learned amodal head (docs/m3_molmo_check.md, docs/m3_wilor_check.md)

- Molmo3 zero-shot: "left/right hand" and "object the hand is holding" pick the right target; no amodal ability.
- WiLoR (frozen): finds the requested hand on 79-100% of held-out frames, handedness correct, projected-mesh box IoU
  0.82-0.85 with the GT full box, and places hidden fingertips / palm well beyond what any visible-only method can.
- Plan change: hand box = WiLoR mesh box, object box = Molmo3 held-object mask padded; the amodal head v3 retrain
  (prep_prompted_m3.py, molmo_prompts.py, train_prompted_m3.sh) is shelved. Training boxes for stage 1/2 should be
  jittered with these localizers' measured errors instead of the DexYCB v2 head's.

### Deployed box errors vs the training jitter (scripts/m3/deployed_box_errors.py)

Deployed boxes on the M3 held-out val frames (HO3D 183, HOI4D 100, ARCTIC 334; E2 excluded as the test set): hand =
WiLoR mesh box (Molmo3 side-hand mask box when WiLoR has no hand of that side), object = Molmo3 held-object mask box.
Pads that zero the median log side ratio: hand x0.98, object x1.01. Errors vs the GT full box (rsd = robust sd;
far miss = centre off > half a side or size off > 2x; missing = no box at all):

| | hand centre rsd | hand logscale rsd | hand far | hand missing | obj centre rsd | obj logscale rsd | obj far | obj missing |
|---|---|---|---|---|---|---|---|---|
| DexYCB v2 jitter (current encodes) | 0.025 | 0.036 | 1.1% | - | 0.022 | 0.034 | 5.8% | - |
| M3 val, all | 0.032 | 0.034 | 3.9% | 4.5% | 0.024 | 0.040 | 2.9% | 3.6% |
| HO3D | 0.029 | 0.024 | 0.0% | 0.0% | 0.022 | 0.029 | 1.6% | 0.5% |
| HOI4D | 0.030 | 0.028 | 2.0% | 0.0% | 0.059 | 0.059 | 8.0% | 1.0% |
| ARCTIC | 0.034 | 0.043 | 6.6% | 8.4% | 0.019 | 0.036 | 2.1% | 6.0% |

Decision: keep the existing box tables and encodes. The core of the deployed error matches the jitter the crops were
encoded with (centre and scale spread within ~0.01 of the reference). The differences are in the tails: ARCTIC hands
(6.6% far, 8.4% no box) and HOI4D objects (8% far). Missing boxes cannot be lifted at deployment and will be reported
as failures. Far-miss crops hold the wrong content, so training on more of them would not teach the model to recover.
Resampled triples: `s3://xray-hands/work/m3/deployed_boxes_v1/jitter_m3_deployed.json`, kept for a later re-encode
if E1 with deployed boxes shows a gap.

### Chunk 1 report (pair 10K, stage 2 hand/obj 5K each)

Quick E1: 130 DexYCB val frames (shard 0/3 of E1, prep_v1 boxes, EMA weights), joined frame by frame with pair_s0.
Medians; chamfer and contact error in the eval's units, lower is better; F-scores and IoU higher is better.

| | stage 1 IoU hand / obj | chamfer hand / obj | F@5 hand / obj | contact F@5 hand / obj | penetration |
|---|---|---|---|---|---|
| pair_s0 at 10K (DexYCB only, step-matched) | 0.343 / 0.354 | 3.22 / 3.20 | 0.817 / 0.806 | 0.686 / 0.871 | 0.95 |
| pair_s0 at 20K (finished) | 0.404 / 0.487 | 2.55 / 2.25 | 0.882 / 0.920 | 0.805 / 0.969 | 0.88 |
| **M3 chunk 1 (10K)** | 0.283 / 0.274 | 3.80 / 3.74 | 0.741 / 0.740 | 0.600 / 0.734 | 1.11 |

M3 beats step-matched pair_s0 on chamfer for 29% (hand) and 33% (object) of frames. DexYCB val loss tells the same
story (hand t0.5: 0.076 vs 0.067). Expected in kind: DexYCB is 35% of the mixture, so 10K M3 steps hold about 3.5K
steps' worth of DexYCB. E1 is DexYCB only and cannot show what the other three sources add; that needs the same eval
on HO3D / HOI4D / ARCTIC val frames with pair_s0 as the baseline.

Spend: $136.67 -> $48.25 ($88.4: three training pods about $78, two eval pods about $10).

### Held-out eval after chunk 1 (scripts/m3/jobs/eval_m3val.sh)

Val frames of the three new sources (40 contact frames each drawn across val sequences; HO3D 31, HOI4D 37, ARCTIC 35
after crop-record filtering), M3 val box tables (GT + jitter), same frames and boxes for every model. Medians:

| set | part | chamfer M3 c1 / s0 20K | F@5 M3 c1 / s0 20K | contact F@5 M3 c1 / s0 20K | M3 lower chamfer than s0 20K |
|---|---|---|---|---|---|
| ARCTIC | hand | 4.03 / 5.48 | 0.72 / 0.58 | 0.40 / 0.30 | 74% |
| ARCTIC | obj | 3.94 / 7.84 | 0.79 / 0.49 | 0.63 / 0.16 | 89% |
| HOI4D | hand | 2.97 / 5.03 | 0.85 / 0.59 | 0.65 / 0.45 | 92% |
| HOI4D | obj | 4.24 / 6.94 | 0.72 / 0.46 | 0.69 / 0.34 | 92% |
| HO3D | hand | 3.75 / 3.59 | 0.74 / 0.73 | 0.68 / 0.67 | 39% |
| HO3D | obj | 4.68 / 3.28 | 0.68 / 0.81 | 0.67 / 0.86 | 23% |

pair_s0 at 10K is no better than at 20K on these sets (full table in the job outputs). Predicted penetration of
the hand into the object is higher for M3 (median 3.4 mm on ARCTIC and HOI4D vs 0.2-0.9 mm), a cost to watch.
- ARCTIC and HOI4D: M3 at 10K steps beats the finished DexYCB-only model by a wide margin. These are the sources
  that differ from DexYCB (bimanual and articulated objects; egocentric, category-level objects).
- HO3D: pair_s0 stays ahead, mostly on the object (YCB objects, as in DexYCB, where pair_s0 has seen about 3x more).
- Spend: $48.25 -> $28.20 (three eval pods).

### Chunk 2 report (pair 10K -> 20K, stage 2 5K -> 10K each)

E1 quick (DexYCB, 130 frames, GT + jitter boxes, medians; hand / object):

| model | ss IoU | chamfer | F@5 | contact F@5 | hand contact err mm | pen mm |
|---|---|---|---|---|---|---|
| M3 chunk 1 (10K) | 0.283 / 0.274 | 3.80 / 3.74 | 0.741 / 0.740 | 0.600 / 0.734 | 4.34 | 1.11 |
| **M3 chunk 2 (20K)** | 0.302 / 0.308 | 3.60 / 3.45 | 0.768 / 0.783 | 0.666 / 0.820 | 4.24 | 1.11 |
| pair_s0 10K | 0.343 / 0.354 | 3.22 / 3.20 | 0.817 / 0.806 | 0.686 / 0.871 | 3.75 | 0.95 |
| pair_s0 20K | 0.404 / 0.487 | 2.55 / 2.25 | 0.882 / 0.920 | 0.805 / 0.969 | 3.13 | 0.88 |

M3 c2 has lower chamfer than c1 in 58% / 53% of frames, than s0 20K in 14% / 18%. On DexYCB it still trails
s0 at 10K: 20K M3 steps hold about 7K steps' worth of DexYCB.

Held-out (same frames and boxes as the chunk 1 eval; medians, hand / object):

| set | model | chamfer | F@5 | contact F@5 | hand contact err mm | pen mm |
|---|---|---|---|---|---|---|
| ARCTIC | M3 c2 | 4.27 / 4.00 | 0.72 / 0.74 | 0.50 / 0.67 | 5.47 | 1.25 |
| ARCTIC | M3 c1 | 4.03 / 3.94 | 0.72 / 0.79 | 0.40 / 0.63 | 5.17 | 3.37 |
| ARCTIC | s0 20K | 5.48 / 7.84 | 0.58 / 0.49 | 0.30 / 0.16 | 8.12 | 0.92 |
| HOI4D | M3 c2 | 2.94 / 3.51 | 0.85 / 0.77 | 0.66 / 0.71 | 3.90 | 2.50 |
| HOI4D | M3 c1 | 2.97 / 4.24 | 0.85 / 0.72 | 0.65 / 0.69 | 3.79 | 3.37 |
| HOI4D | s0 20K | 5.03 / 6.94 | 0.59 / 0.46 | 0.45 / 0.34 | 5.86 | 0.18 |
| HO3D | M3 c2 | 3.63 / 3.78 | 0.77 / 0.70 | 0.64 / 0.81 | 4.77 | 1.74 |
| HO3D | M3 c1 | 3.75 / 4.68 | 0.74 / 0.68 | 0.68 / 0.67 | 4.45 | 1.58 |
| HO3D | s0 20K | 3.59 / 3.28 | 0.73 / 0.81 | 0.67 / 0.86 | 4.33 | 1.59 |

M3 c2 lower chamfer than s0 20K: ARCTIC 83% / 89%, HOI4D 95% / 86%, HO3D 45% / 32%. Than M3 c1: 59-66% (hand),
46-52% (object).
- Penetration fell on ARCTIC (3.4 -> 1.3 mm) and HOI4D (3.4 -> 2.5 mm) with contact F@5 held or up, so the
  chunk 1 excess was partly undertraining. HOI4D is still well above GT (about 1 mm).
- HO3D object: chamfer 4.68 -> 3.78, closing on s0 (3.28).
- Gains from chunk 1 to 2 are steady but modest; the medians move less than the win rates suggest on objects.
- Spend: $221.22 -> $125.81 ($95.4: three training pods, two eval pods).

### Chunk 3 report (final: pair 20K -> 30K, stage 2 10K -> 15K each, LR decayed to 0 over the chunk)

E1 quick (DexYCB, 130 frames, GT + jitter boxes, medians; hand / object):

| model | ss IoU | chamfer | F@5 | contact F@5 | hand contact err mm | pen mm |
|---|---|---|---|---|---|---|
| **M3 final (30K)** | 0.365 / 0.376 | 3.07 / 2.84 | 0.831 / 0.850 | 0.747 / 0.918 | 3.56 | 0.88 |
| M3 chunk 2 (20K) | 0.302 / 0.308 | 3.60 / 3.45 | 0.768 / 0.783 | 0.666 / 0.820 | 4.24 | 1.11 |
| pair_s0 20K | 0.404 / 0.487 | 2.55 / 2.25 | 0.882 / 0.920 | 0.805 / 0.969 | 3.13 | 0.88 |

M3 final has lower chamfer than c2 in 79% / 76% of frames, than s0 20K in 25% / 35%. The decay chunk gave the
largest single gain of the run. On DexYCB M3 now sits between s0 10K and s0 20K, at the same penetration as s0.

Held-out (same frames and boxes as before; medians, hand / object):

| set | model | chamfer | F@5 | contact F@5 | hand contact err mm | pen mm |
|---|---|---|---|---|---|---|
| ARCTIC | **M3 final** | 3.56 / 2.98 | 0.80 / 0.86 | 0.60 / 0.81 | 4.73 | 2.02 |
| ARCTIC | M3 c2 | 4.27 / 4.00 | 0.72 / 0.74 | 0.50 / 0.67 | 5.47 | 1.25 |
| ARCTIC | s0 20K | 5.48 / 7.84 | 0.58 / 0.49 | 0.30 / 0.16 | 8.12 | 0.92 |
| HOI4D | **M3 final** | 2.34 / 3.29 | 0.92 / 0.77 | 0.72 / 0.82 | 3.17 | 1.90 |
| HOI4D | M3 c2 | 2.94 / 3.51 | 0.85 / 0.77 | 0.66 / 0.71 | 3.90 | 2.50 |
| HOI4D | s0 20K | 5.03 / 6.94 | 0.59 / 0.46 | 0.45 / 0.34 | 5.86 | 0.18 |
| HO3D | **M3 final** | 3.13 / 3.18 | 0.81 / 0.79 | 0.66 / 0.81 | 4.13 | 1.40 |
| HO3D | M3 c2 | 3.63 / 3.78 | 0.77 / 0.70 | 0.64 / 0.81 | 4.77 | 1.74 |
| HO3D | s0 20K | 3.59 / 3.28 | 0.73 / 0.81 | 0.67 / 0.86 | 4.33 | 1.59 |

M3 final lower chamfer than s0 20K: ARCTIC 91% / 100%, HOI4D 97% / 95%, HO3D 68% / 45%. Than M3 c2: 71-86%.
- Every set improved on every chamfer, F@5 and contact metric from c2.
- HO3D: M3 now beats s0 on the hand and ties on the object (3.18 vs 3.28 median, 45% win rate).
- Penetration: down on HOI4D (2.5 -> 1.9 mm) and HO3D (1.7 -> 1.4 mm), up on ARCTIC (1.3 -> 2.0 mm), level with
  s0 on DexYCB. Still above s0 on the held-out sets, where s0's shapes are much worse (it rarely gets close enough
  to penetrate).
- DexYCB gap to s0 20K: M3 sees DexYCB in 35% of steps, so 30K M3 steps hold about 10.5K DexYCB steps.
  Matching s0 on DexYCB would need about 60K steps at this mix, or a higher DexYCB weight.
- Spend, chunk 3 (approximate, by pod hours): about $86 (three training pods, two eval pods).
  Whole M3 training run: about $290 (chunks $88 + $95 + $86, held-out evals $20), plus about $37 for data prep.
