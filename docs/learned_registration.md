# Learned registration: a depth-ratio head on the two parts' stage 1 latents

The head reads the hand and object exchange-off stage 1 latents (8×16³ each) plus r-free per-cell ray geometry, and
predicts log rho = log(r_obj / r_hand) with a Gaussian NLL (`sight_of_hand/pair/rho_head.py`, 5.5M parameters).
It is trained on encoded GT latents with flow-noise augmentation (`scripts/rho/train_rho.py`), and used at test time
on latents the paired model samples itself (`eval_pair --obj-depth learned`): exchange-off pass, head, exchange-on pass.

## DexYCB (s0; pair_s0 model, deployed boxes)

Training (`rho_dex_v2`, 20k steps, RTX 6000 Ada, 25 min): held-out median ratio error 1.45% (p90 5.0%) on 2,456 GT-latent
pairs, against 5.4% for rho = 1 and 5.2% for the training median. Train error 0.47%: the head overfits.
The predicted sigma is overconfident by the end (calib68 0.25; 0.69 at step 2000).

On sampled latents (E1 eval frames, 330 of 390 before the 4 h pod limit): median 1.44%, p90 4.4%, 20% within 0.5%,
64% within 2%. The head transfers from encoded to sampled latents with no loss.

Reconstruction, medians over the 310 frames common to all three runs (camera-frame mm):

| Object depth | Hand chamfer | Object chamfer | Object F@2 | Object contact F@5 | Soup F@5 | Penetration |
|---|---|---|---|---|---|---|
| GT | 2.58 | 2.43 | 0.530 | 0.994 | 0.876 | 0.87 |
| Learned rho | 2.70 | 6.76 | 0.184 | 0.380 | 0.670 | 1.02 |
| Hand depth (rho = 1) | 3.14 | 25.37 | 0.045 | 0.087 | 0.504 | 3.54 |

By learned-rho error (290-frame partial; object chamfer learned / GT, contact F@5 learned):

| Ratio error | Frames | Object chamfer | Contact F@5 |
|---|---|---|---|
| < 0.5% | 57 | 2.6 / 2.1 | 0.99 |
| 0.5–1% | 45 | 3.8 / 2.5 | 0.61 |
| 1–2% | 74 | 6.5 / 2.5 | 0.33 |
| 2–4% | 75 | 12.1 / 2.8 | 0.14 |
| > 4% | 39 | 24.0 / 5.4 | 0.00 |

Below 0.5% the pipeline matches GT depth; the remaining gap is ratio precision. DexYCB cameras are about 0.9 m away,
so 1.5% is about 13 mm of object placement. Target: about 0.5%.

Next: contact search in a narrow window around the learned rho (GT-shape ceiling 0.23%), and more training data for
the head (M3).

## Four sets (DexYCB, ARCTIC, HO3D, HOI4D; 62k training pairs)

Val on encoded (GT) stage 1 latents, |rho_hat / rho - 1| in percent; best checkpoint by the mean of the four medians.

| set | v1 median | v1 p90 | v2 median | v2 p90 | v2 within 1% | v2 within 2% |
|---|---|---|---|---|---|---|
| DexYCB | 1.40 | 4.9 | **0.92** | 4.5 | 53% | 77% |
| ARCTIC | 0.84 | 4.4 | **0.56** | 3.6 | 67% | 81% |
| HO3D | 2.33 | 6.8 | **1.62** | 6.4 | 36% | 56% |
| HOI4D | 1.70 | 5.9 | **1.17** | 6.2 | 45% | 65% |

- v1 (`rho_m3_v1`, 5.5M): per-part conv stems to 8^3 tokens, one joint transformer over both parts, CLS -> (mu, log sigma).
  40k steps, batch 64.
- v2 (`rho_m3_v2b`, 7.1M; `train_rho.py --arch v2`): the same stems, 2 self-attention layers within each part, 2 global
  self-attention layers over both parts + CLS (coarse mu0), then a plane sweep: 31 candidates over mu0 +/- 0.15 in
  log rho place the object's tokens at rho_k p_o, and 2 hand -> object cross-attention blocks with 3D rotary position
  (q . k depends on p_h - rho_k p_o only) score each candidate; soft-argmax is the estimate. 50k steps, batch 32,
  0.22 s/step on an RTX 6000 Ada (~3 h). Checkpoint: `s3://xray-hands/work/b0/jobs/rho_m3_v2b/out/rho/rho_head.pt`.
- The sweep refines its own coarse estimate on every set (DexYCB 1.33 -> 0.92, ARCTIC 0.93 -> 0.56).
- The median drops 30-35% everywhere; the tail barely moves (p90 4.5-6.4). The frames v1 gets wrong are mostly the ones
  v2 gets wrong (per-frame error correlation 0.44-0.89), and only ~1% of frames are off by more than 13%, so the tail
  is not the sweep window missing: it is frames the latents do not settle.
- sigma is overconfident (calib68 0.26-0.49, 0.68 if calibrated); a temperature fit on val is needed before using it.
- Not yet measured on sampled latents (eval_pair --obj-depth learned); v1 showed no encoded -> sampled gap.

### Where v2 fails: approach frames, not grasps

Every set mixes grounded contact frames with "approach" frames: the hand within a few cm of the object but not
touching it (`kind`, `min_sd_mm` in each build's index.parquet). Joined to the v2 val predictions (3,982 pairs):

| set | contact median | contact p90 | approach median | approach p90 |
|---|---|---|---|---|
| DexYCB | **0.69** | 2.1 | 2.53 | 9.3 |
| ARCTIC | **0.50** | 2.9 | 0.94 | 5.5 |
| HO3D | **1.12** | 3.7 | 4.28 | 10.2 |
| HOI4D | **0.86** | 3.0 | 3.21 | 11.2 |

| v2 error bin | frames | share approach |
|---|---|---|
| < 0.5% | 1287 | 11% |
| 0.5-1% | 855 | 14% |
| 1-2% | 832 | 22% |
| 2-5% | 653 | 47% |
| 5-13% | 311 | 73% |
| > 13% | 44 | 93% |

Approach frames are 26% of val but 73% of the > 5% errors and 93% of the > 13% ones. By the GT hand-object distance:
penetrating or touching 0.68% median, 0-5 mm 0.69%, 5-20 mm 1.30%, 20-50 mm 3.14% (p90 10.4%). Without contact the
depth gap is genuinely unobserved: a 3-5 cm gap at 0.8 m is 4-6% of depth, the size of the errors. The DexYCB
benchmark split (lcd_v1, 495 frames) is all contact frames, where v2's val error is 0.69% median, 2.1% p90.

### Calibration

The NLL-trained sigma is too small: |y - mu| < sigma on 41% of val pairs (68% if calibrated). The median of
|y - mu| / sigma gives one temperature, T = 1.89: sigma x T covers 67% within 1 and 90% within 2 (95% if Gaussian, so the
tail is heavier than Gaussian). sigma does rank the errors (Spearman 0.57; approach frames get 1.64% vs 0.55% median
sigma), and the top 10% of sigma holds half of the > 5% errors.

## Benchmark: DexYCB lcd_v1 with the v2 head (494 contact frames, test split)

M3 model (m3r_pair + m3r 512 stage 2), object depth from `rho_m3_v2b` on the model's own sampled latents, scored by
sight-of-hand-eval `score.py` (wrist-aligned; mm). MANO fits from this run (`bench_m3v2_mano`).

| median | hand MPJPE | hand CD | obj CD | obj F@5 | obj F@10 | contact hand F@5 | contact obj F@5 |
|---|---|---|---|---|---|---|---|
| Ours, true depth | 8.30 | 3.01 | 3.58 | 0.76 | 1.00 | 0.65 | 0.86 |
| **Ours, learned depth (v2)** | 8.73 | 3.17 | **6.88** | **0.42** | **0.76** | 0.60 | **0.43** |
| HORT | 7.92 | 3.25 | 7.54 | 0.36 | 0.69 | 0.62 | 0.36 |
| HOISDF | 8.10 | 3.33 | 9.50 | 0.29 | 0.57 | 0.62 | 0.24 |
| MCC-HO | 7.92 | 3.25 | 19.67 | 0.17 | 0.34 | 0.61 | 0.11 |

Means: learned depth obj CD 10.55, F@5 0.47 against HORT 8.59, 0.40 (true depth 5.62, 0.71). Per frame we beat HORT's
object chamfer on 52%.

- The depth ratio on these frames is worse than on val: |rho_hat / rho - 1| median 1.33%, p90 3.5% (val contact frames
  0.69%, 2.1%); sigma covers 27%. Test split and sampled latents both differ from val, and this run does not separate
  them.
- Object chamfer follows the depth error: < 0.5% (115 frames) 3.8 vs HORT 7.1; 0.5-1% (89) 4.4 vs 6.7; 1-2% (131) 7.2
  vs 7.5; 2-5% (139) 12.3 vs 8.3; > 5% (21) 28.2 vs 16.2. Below 1% depth error (41% of frames) the reconstruction is
  close to the true-depth row; above 2% HORT wins.

### Encoded vs sampled latents, on contact frames

The earlier "no encoded -> sampled gap" for v1 was measured over all val frames, where the approach frames dominate the
error. On contact frames alone there is a gap. On the 280 DexYCB val contact frames that also have a sampled-latent
eval (E1, pair_s0, v1 head), v1 is 0.94% median on encoded latents and 1.34% on sampled ones (p90 3.1 -> 4.1); v2 is
0.53% on the same frames, encoded. On the benchmark (test split, sampled) v2 is 1.33%. So most of the remaining
benchmark error is probably the head reading sampled rather than encoded latents: the case for training it on
sampled latents.

### Detecting approach frames

v2's sigma separates approach from contact frames with AUROC 0.85 (DexYCB 0.92, HOI4D 0.91, HO3D 0.80, ARCTIC 0.67).
Keeping the 80% of frames with the lowest sigma drops the approach share from 26% to 13% and keeps 93% of contact frames
(error median 0.69%, p90 2.5%). Every reconstruction eval so far (E1, lcd_v1) is contact frames only.

## Noisy-depth stage 1 fine-tune on the benchmark

`pair_s0_rhojit4`: pair_s0 (DexYCB) fine-tuned 4k steps with the object's depth jittered (sd 0.021 in log rho, 5% tail
at 0.08, 20% exact); its target is the GT occupancy seen from the jittered crop (decoded from the stored stage 1 latent,
rescaled, re-encoded). GT-depth val loss unchanged (obj t0.5 0.0502 -> 0.0504). Stage 2 s0_hand_512 / s0_obj_512,
v2 head. DexYCB lcd_v1, 495 frames:

| | median obj CD | median obj F@5 | mean obj CD | mean obj F@5 | median hand CD |
|---|---|---|---|---|---|
| M3, true depth | 3.58 | 0.76 | 5.62 | 0.71 | 3.01 |
| M3, learned (v2) | 6.90 | 0.42 | 10.64 | 0.47 | 3.17 |
| DexYCB + depth-noise fine-tune, learned (v2) | 6.99 | 0.40 | 9.71 | 0.48 | 2.85 |
| HORT | 7.54 | 0.36 | 8.59 | 0.40 | 3.25 |

The fine-tune does not absorb the depth error. On the eval's own object chamfer by rho-error bin it is better below
0.5% (3.1 vs 3.8) and worse at 2-5% (11.2 vs 8.7), the frames it was meant to fix. The base models differ (DexYCB-only
vs M3), so this is not a clean ablation, but the 2-5% bin moving the wrong way is not explained by that.

Gating on v2's sigma (M3 row, same frames for both methods): lowest 80% sigma, ours 6.48 / 8.99 (median / mean obj CD)
vs HORT 7.45 / 8.36; lowest 40%, 5.42 / 7.39 vs 7.38 / 8.17. Only the most confident 40% beats HORT on both.

## Baselines given the true depth ratio (oracle depth)

To separate shape quality from depth, each baseline's object is moved along the camera ray (scaled about the real
camera centre) so that its bounding-box centre distance over the hand's equals the ground-truth ratio. HORT predicts
in a virtual crop camera; its `hand_v_cam` is the same hand translated into the real camera, so the scaling is done
there. Hands are untouched. lcd_v1, 495 contact frames, object CD in mm.

| row | obj CD median | obj CD mean | obj F@5 median | contact obj F@5 |
|---|---|---|---|---|
| ours, true depth ratio | 3.58 | 5.62 | 0.76 | 0.69 |
| HORT, true depth ratio | 6.60 | 7.54 | 0.42 | 0.48 |
| HOISDF, true depth ratio | 7.32 | 9.58 | 0.39 | 0.43 |
| MCC-HO, true depth ratio | 18.39 | 20.85 | 0.17 | 0.13 |
| ours, v2 learned ratio | 6.90 | 10.64 | 0.42 | 0.46 |
| HORT, own depth | 7.54 | 8.59 | 0.36 | 0.42 |
| HOISDF, own depth | 9.52 | 11.93 | 0.29 | 0.31 |

With depth equalised, ours halves HORT's median object error (3.58 vs 6.60) and nearly doubles F@5; the gap is shape
and contact, not depth. With learned depth, ours roughly matches HORT at its own depth. The remaining lever is the depth
ratio itself.

## Monocular depth models for the ratio (MoGe-2, MoGe-3)

A depth model is an extra perception pass instead of the learned head. Per frame: run the model with the GT field of
view, take the median depth over the hand mask and over the object mask, and divide. Medians see the front surface,
not the bounding-box centre, so each is corrected by the predicted mesh's centre / median z-buffer depth over the same
pixels (scale-invariant). With GT depth maps this correction using our generated meshes gives 0.46% median, which is
the ceiling for the approach. `scripts/depthmodels/moge_masked.py`, lcd_v1, 485–490 frames; |ratio error|.

| ratio source | median | p75 | p90 | < 1% |
|---|---|---|---|---|
| GT depth map, corrected with our meshes (ceiling) | 0.46% | 0.86% | 1.94% | 78% |
| MoGe-2 ViT-L (normal), corrected | 4.02% | 6.57% | 11.05% | 12% |
| MoGe-3 ViT-L, corrected | 3.14% | 5.73% | 11.87% | 16% |
| MoGe-3 ViT-g, corrected | 2.73% | 5.09% | 10.27% | 20% |
| learned v2 head (sampled latents) | 1.24% | | 3.82% | |

The MoGe errors are unbiased (signed median about 0) but noisy: 3% of 70 cm is about 2 cm, the order of the
hand-object depth offset itself. Absolute hand depth is off by 9% median, which the ratio cancels. MoGe's error is
nearly uncorrelated with the head's (r = 0.14), but averaging in log space helps little: 0.2·MoGe-3-g + 0.8·head gives
1.16% median vs 1.24%, and p90 gets worse. On these frames a general monocular depth model does not replace the
learned head; it is 2–3× worse.

### Is MoGe's relative depth right? And real stereo (DexYCB's D415 sensor depth)

`scripts/depthmodels/analysis/depth_diag.py` compares each depth map with the GT surface depth on the same mask pixels,
after one global scale that matches the hand's median (so only relative depth is tested). The GT hand-object gap
(median object depth minus median hand depth) is 42 mm median on these frames.

| depth source | order right (gap > 10 mm) | gap error, median / p90 (mm) | local shape error hand / object (mm) | ratio error median / p90 |
|---|---|---|---|---|
| MoGe-2 ViT-L | 78% | 34 / 94 | 13.2 / 9.3 | 4.02% / 11.3% |
| MoGe-3 ViT-L | 82% | 28 / 90 | 11.4 / 8.8 | 3.14% / 11.9% |
| MoGe-3 ViT-g | 88% | 22 / 83 | 9.9 / 7.2 | 2.73% / 10.3% |
| D415 sensor depth (active IR stereo, 55 mm baseline) | 92% | 9 / 38 | 7.3 / 6.4 | 1.39% / 4.9% |
| learned v2 head | | ~9 (1.24% of ~0.7 m) | | 1.22% / 3.7% |

MoGe usually gets the order right and is unbiased, but its gap error (22–34 mm) is about half the gap itself, and even
within one part its surface is off by about 1 cm. Fitting it affinely to the predicted hand mesh's depth (to fix
shift as well as scale) makes it worse (3.8–4.1%), so the error is not a global affine one. Eroding the masks by 5 px
changes nothing, so it is not edge bleeding.

Real stereo depth is what the learned head should be compared with: the D415 sensor depth that ships with DexYCB is
a stereo measurement on exactly these frames. It is about as accurate as the learned head (1.39% vs 1.22% median),
and its errors are almost uncorrelated with the head's (r = 0.07). Averaging the two in log space gives **0.96%**
median (p90 3.4%), the first result under 1%. Note that DexYCB's GT poses were fitted partly to this depth, which
favours the sensor.

## Test-time sweep variants on the trained v2 head (no retraining)

`train_rho.py --eval-only CKPT --eval-variants` re-runs the sweep of `rho_m3_v2b` in different ways on the four
validation sets (encoded latents, 3,982 pairs; 2,955 contact, 1,027 approach). Median |ratio error|:

| variant | all | contact | contact p90 | approach |
|---|---|---|---|---|
| coarse guess only | 1.28% | 1.11% | 3.68% | 2.51% |
| v2 as trained (31 candidates at 1%) | 0.89% | 0.69% | 2.52% | 2.40% |
| parabola fit to the peak | 0.88% | 0.70% | 2.51% | 2.61% |
| 151 candidates at 0.2% | 0.89% | 0.69% | 2.54% | 2.42% |
| second pass, 31 at 0.2% around the answer | 0.88% | 0.69% | 2.51% | 2.46% |
| re-centre on own answer, same window, ×6 | 0.89% | 0.69% | 2.56% | 2.44% |
| re-centre with shrinking window (6, 3, 1.5%) | 0.88% | 0.69% | 2.49% | 2.50% |

Nothing moves. Candidate spacing is not the bottleneck: the scorer is a smooth function of ρ whose peak is already
located to well under 1%, so sampling it more densely or more locally returns the same answer. Re-centring is a fixed
point for the same reason: the score at a given ρ does not depend on where the window is. Iterative refinement can only
help if something changes between steps (new evidence, or features updated at the current estimate, as in RAFT-style
update operators); the precision limit is in what the scorer sees, not in how it is searched.

## v3: looped refinement with image features (`--arch v3`, `RhoHeadV3`)

Motivation: the test-time variants above show the v2 sweep is a fixed point; refinement can only help if each step
sees something new. v3 keeps v2's encoder (stems, per-part and global self-attention, coarse rho_0 from the summary
token) and replaces the sweep with one weight-shared block applied T times:

1. place the object tokens at the current rho (positions rho_t p_o; the hand stays at p_h);
2. 3D-RoPE self-attention over all hand + object tokens, so attention depends on relative 3D offsets at this rho;
3. cross-attention to image tokens: both conditioning crops (full unmasked RGB, 224 px) through a frozen DINOv2
   ViT-S/14, 2 x 256 patch tokens, each with its mask fraction and a Fourier code of its ray direction in the hand
   crop's frame; re-read every loop as an anchor (as LoopMap re-injects DINOv3 features);
4. attention-pooled readout -> correction and sigma: log rho_{t+1} = sg(log rho_t) + 0.1 tanh(delta).

The encoder tokens are re-injected each loop (zero-initialised projection). Training unrolls 2–6 loops (random per
step) from rho_0 or, for half the batches, from a perturbed start y + U(±8%); the loss is NLL on rho_0 plus
gamma-weighted NLL at every loop (gamma 0.8, later loops weigh more). Gradients stop through rho between loops (as in
RAFT) and flow through the token state. Evaluation runs 8 loops and reports the error after each. 7.05M trained
parameters (DINOv2 frozen, not saved); about 0.2 s per step at batch 32 on an RTX 6000 Ada.

### v3 result (rho_m3_v3, encoded latents, same data and steps as v2b)

Validation median |ratio error|, last checkpoint (50k steps); v3 shown as coarse -> loop 1 / 2 / 4 / 8:

| set | v2b (coarse -> sweep) | v3 coarse | v3 loop 1 | loop 2 | loop 4 | loop 8 |
|---|---|---|---|---|---|---|
| DexYCB | 1.34 -> 0.91 | 1.38 | 1.11 | 1.01 | 1.00 | 1.04 |
| ARCTIC | -> 0.56 | 0.84 | 0.68 | 0.67 | 0.62 | 0.65 |
| HO3D | -> 1.62 | 2.41 | 1.90 | 1.91 | 2.02 | 2.14 |
| HOI4D | -> 1.17 | 1.62 | 1.26 | 1.23 | 1.17 | 1.10 |

v3 does not beat v2: about 10% worse on DexYCB and ARCTIC, worse on HO3D, level on HOI4D. The loops do refine (coarse
-> loop 4 removes 25–30% of the error), mostly in the first two loops, and drift slightly past the 6 loops seen in
training. It is not overfitting more than v2 (train median 0.54% vs v2's 0.37%); it fits less well. Likely reasons:
a single correction regressed from one placement is a weaker signal than the sweep's side-by-side comparison of 31
placements; and the frozen 224 px DINOv2-S features add little at the millimetre scale. A hybrid (a local sweep inside
each loop, with the recurrent state) keeps both.

### v2 and v3 on generated latents (what the benchmark feeds the head)

Validation pairs re-generated with the M3 pair model (`rho_sampled/`: DexYCB 2,336, ARCTIC 855, HO3D 377, HOI4D
294). Median |ratio error| (v3 at loop 8):

| set | v2 encoded | v2 generated | v3 encoded | v3 generated |
|---|---|---|---|---|
| DexYCB | 0.92 | 1.27 | 1.03 | 1.28 (1.23 at loop 2–4) |
| ARCTIC | 0.56 | 0.84 | 0.66 | 0.82 |
| HO3D | 1.60 | 3.08 | 2.07 | 2.62 |
| HOI4D | 1.17 | 1.78 | 1.11 | 1.55 |

| frames (same pairs) | v2 encoded | v2 generated | v3 encoded | v3 generated |
|---|---|---|---|---|
| contact, median / p90 | 0.69 / 2.54 | 1.08 / 4.19 | 0.82 / 2.76 | 1.06 / 3.74 |
| approach, median / p90 | 2.43 / 8.85 | 2.86 / 9.65 | 2.42 / 8.74 | 2.62 / 9.33 |

The encoded -> generated gap is confirmed (v2 contact 0.69% -> 1.08%). v3 loses less in the shift (its image tokens
are the same either way), so on generated latents it matches v2's median and has a better tail (contact p90 3.74% vs
4.19%), although it is worse on encoded latents. Neither head has yet been trained on generated latents.

## v3b: v2's sweep inside every loop (`--arch v3b`, `RhoHeadV3b`)

v3 regressed one correction per loop from a single placement and lost v2's side-by-side comparison of placements.
v3b is the RAFT-shaped fix: at every loop, score candidates around the current estimate (RAFT's per-iteration
correlation lookup is this local sweep), then update a state so the next sweep sees new features.

- Loop 0 is v2 exactly: 31 candidates over ±15% around rho_0, hand -> object cross-attention with 3D RoPE, scores,
  soft-argmax. Loading a v2 checkpoint therefore reproduces v2 at loop 0 (checked).
- Loop t ≥ 1: 15 candidates over ±4% · 0.5^(t-1) (min ±0.5%) centred on the previous answer.
- Between loops: hand tokens move toward the probability-weighted post-cross-attention tokens (learned gate, 0 at
  init), then read both crop images (frozen DINOv2-S, 2 x 256 tokens with mask fraction and ray direction; output
  projections zero-initialised).
- Loss: v2's loss on loop 0 (NLL on rho_0, two-hot CE, NLL), plus two-hot CE + NLL at every later loop (gamma 0.8).
  2–4 loops in training, 5 at evaluation.
- Warm-started from the v2 retrain on generated latents (rho_m3_v2s), 30k steps at lr 1e-4; about 0.45 s/step.

## Retraining on generated latents (rho_m3_v2s, rho_m3_v3s)

Both heads retrained with the generated latents added as extra sources (weight 3×; ARCTIC 2,000, HO3D 2,368, HOI4D
2,000 train pairs; no DexYCB generated train pairs, as its sampling pod's network failed), checkpoint chosen on
generated val. Generated val, median |ratio error|:

| set | v2b | v2s | v3 | v3s |
|---|---|---|---|---|
| DexYCB | 1.27 | 1.26 | 1.28 | 1.41 |
| ARCTIC | 0.84 | 0.89 | 0.82 | 1.00 |
| HO3D | 3.08 | 3.04 | 2.62 | 2.35 |
| HOI4D | 1.78 | 1.77 | 1.55 | 1.69 |
| contact, median / p90 | 1.08 / 4.19 | 1.08 / 3.94 | 1.06 / 3.74 | 1.16 / 4.15 |

Training on generated latents does not close the encoded -> generated gap (contact median 1.08% either way; only the
tail improves a little). With these amounts of data, the generated shapes appear to carry less depth information than
the encoded ones, rather than a learnable shift. That points at inputs other than the shape latents (the image) as
the remaining source of precision.

## v3b result (`rho_m3_v3bs`, warm-started from `rho_m3_v2s`, 30k steps, generated + encoded latents, images on)

Best checkpoint by the generated-val select metric: step 15,000. Median |ρ̂/ρ − 1| (%):

| val set | v2s | v3b loop 1 (v2 sweep) | v3b final (loop 5) |
|---|---|---|---|
| DexYCB generated | 1.26 | 1.27 | 1.29 |
| ARCTIC generated | 0.89 | 0.94 | 0.89 |
| HO3D generated | 3.04 | 2.97 | 2.97 |
| HOI4D generated | 1.77 | 1.78 | 1.82 |
| DexYCB encoded | — | 0.93 | 0.92 |

Contact / approach frames (median / p90):

| head | generated contact | generated approach | encoded contact |
|---|---|---|---|
| v2b | 1.08 / 4.19 | 2.86 / 9.65 | 0.69 / 2.51 |
| v2s | 1.08 / 3.94 | 2.72 / 9.85 | 0.76 / 2.66 |
| v3b | 1.09 / 4.13 | 2.72 / 9.60 | 0.73 / 2.51 |

The refining loops move the median by about ±0.03 at every checkpoint, which is noise. Image tokens and the local
re-sweep add nothing on top of v2. Taken with the null test-time variants, v3, and the generated-latent retrains, the
learned head appears to be at the limit of what these inputs give: about 1.1% on generated contact frames. Further
architecture work on the head is unlikely to pay. The remaining options are a different depth signal (stereo, where
available: 0.96% when fused) or accepting about 1% and measuring what it costs downstream.

## v4: fine contact tokens (`--arch v4`, `RhoHeadV4`)

v2's tokens are 8^3 per part (each about 3 cm of the crop cube), but the target is about 0.5% of depth (about 4 mm).
Every sweep and loop variant on those tokens stalls at the same about 1%, while the geometric contact search on true
meshes at full resolution reached 0.23%. v4 adds resolution where the parts meet:

- Loop 0 is exactly v2 (warm start from `rho_m3_v2s`; checked equal on CPU).
- Fine tokens: each part re-tokenised at the latent's native 16^3 (conv stem without stride), plus a Fourier code of
  the cell geometry and its coarse token's context (nearest-upsampled v2 tokens after global attention).
- Contact zone: at the current rho, keep the 384 hand tokens nearest the object's coarse tokens and the 384 object
  tokens nearest the hand's, ranked by distance / cell minus a learned saliency (lets it prefer surface over empty
  space; the kept tokens are scaled by 2 sigmoid(saliency) so the saliency gets a gradient).
- One self-attention layer per part over the kept tokens, then a fine sweep: 33 candidates over +-4% (0.25% steps)
  around v2's answer, 2 hand -> object cross-attention blocks with 3D RoPE, and the same CE + NLL loss.
- v4L (looped): later fine loops re-centre on the previous answer, halve the window (+-2%, +-1%), re-select the contact
  tokens, and move the kept hand tokens toward the probability-weighted post-cross tokens (gate, 0 at init).
- 10.6M parameters. Runs: `rho_m3_v4s` (one fine loop) and `rho_m3_v4ls` (1-3 fine loops in training, 4 at eval), 30k
  steps each on the same encoded + generated mix as v2s.

### v4 result: the fine stage makes it worse

Both runs finished (30k steps). Median |ρ̂/ρ − 1| (%) at the final step; "coarse sweep" is loop 0 (v2's sweep inside
the same model), "fine" the fine-token stage(s):

| val set | v2s | v4 coarse sweep | v4 fine | v4L coarse sweep | v4L fine (1 / 2 / 3 / 4 loops) |
|---|---|---|---|---|---|
| DexYCB encoded | — | 0.92 | 0.94 | 0.95 | 0.98 / 1.00 / 1.00 / 1.00 |
| ARCTIC encoded | — | 0.65 | 0.78 | 0.66 | 0.76 / 0.78 / 0.78 / 0.78 |
| DexYCB generated | 1.26 | 1.30 | 1.32 | 1.31 | 1.34 / 1.35 / 1.34 / 1.34 |
| ARCTIC generated | 0.89 | 0.89 | 0.94 | 0.89 | 0.93 / 0.95 / 0.95 / 0.96 |
| HO3D generated | 3.04 | 3.11 | 3.09 | 3.19 | 3.23 / 3.33 / 3.30 / 3.33 |
| HOI4D generated | 1.77 | 1.94 | 1.97 | 2.03 | 2.00 / 2.02 / 2.01 / 2.02 |

Contact frames (median / p90), best checkpoint:

| head | generated contact | encoded contact |
|---|---|---|
| v2s | 1.08 / 3.94 | 0.76 / 2.66 |
| v3b | 1.09 / 4.13 | 0.73 / 2.51 |
| v4 | 1.17 / 3.96 | 0.84 / 2.79 |
| v4L | 1.24 / 4.37 | 0.96 / 3.05 |

The fine stage is worse than the coarse sweep it starts from, on every set, and looping it makes no difference after
the first fine loop. Training error is also higher than v3b's (median |Δlog ρ| 0.0036 against 0.0024), so the fine
stage is not just overfitting: it fails to learn a sharper answer from the native-resolution latent. Either the 16^3
latent near the contact does not pin the geometry more tightly than the 8^3 tokens do, or this contact-token design is
the problem (selection by distance plus an untrained saliency may keep mostly empty space). A decisive, cheap check
separates the two: run the geometric contact search on the decoded generated meshes (not GT, whose ceiling is 0.23%)
in a window around v2's answer. If that gets well below 1%, the information is there and the learned fine stage is at
fault; if not, the generated shapes do not carry it.

## v5: fine sweep on decoded surface points (`--arch v5`, `RhoHeadV5`)

v4's failure was its token selection: ranking by distance to the other part's 16^3 tokens, which fill the whole crop
cube, empty space included, kept mostly empty cells, and its learned saliency never trained (weights about ±0.2 against
a distance term spanning tens of cells). v5 uses the real surfaces instead.

- Decoded shapes: the generated first-pass latents (per-part LoRAs, exchange off) decode to complete, sound shapes.
  On 8 DexYCB val frames placed at true depth, the decoded surfaces lie 2–5 mm (median) from the GT surface, about
  one 64^3 voxel (3.5 mm); the hand shell reads 4–5 mm because the decoded grid is one voxel thick
  (`scratchpad viz/decoded_generated.png`).
- `sight_of_hand/pair/ss_decoder.py`: a standalone port of Pixal3D's ss decoder (ss_dec_conv3d_16l8, weights from
  TencentARC/Pixal3D) and `surface_points`: occupied 64^3 cells, 4,096 per part, with normals from the logit
  gradient. Each part is decoded once (its shape does not depend on rho); at inference this grid already exists (the
  pipeline decodes it before stage 2). Decoding all 78k train + val pairs (encoded and generated) takes about 25 min
  on one GPU; cached at `s3://xray-hands/work/b0/rho_points_v1`.
- Loop 0 is exactly v2 (warm start from `rho_m3_v2s`; checked equal on CPU).
- Contact selection, at the current rho: the 256 hand surface points nearest the object's surface and the 256 object
  points nearest the hand's. On the 8 frames at true rho, the selected hand points lie 2–5 mm (median) from the object
  surface on 6 frames and 9–12 mm on 2 (lighter grasps), against 27–52 mm for all hand points.
- Point features: the latent sampled at the point (trilinear), its normal and ray geometry in the hand frame, and its
  coarse v2 token. One self-attention layer per part, then a fine sweep: 33 candidates over ±4% around v2's answer,
  2 hand -> object cross-attention blocks with a finer 3D RoPE (wavelengths 0.2%–50% of hand depth), the same CE + NLL
  loss.
- v5L (looped): later loops re-centre on the previous answer, halve the window, re-select the contact points at the
  new rho (an ICP-like correspondence step) and move the selected hand point features toward the probability-weighted
  post-cross features (gate, 0 at init).
- 9.7M parameters. Runs `rho_m3_v5s` (one fine loop) and `rho_m3_v5ls` (1–3 fine loops in training, 4 at eval),
  30k steps each, same data mix as v2s.

### v5 result: the surface stage helps on clean shapes, barely on generated ones

Both runs finished (30k steps). Median |ρ̂/ρ − 1| (%), "coarse" = v2's sweep inside the model, "fine" = the
surface-point stage. v5 at its best (= last) step; v5L at its last step (its best by the generated-val select metric
was step 10k):

| val set | v5 coarse → fine | v5L coarse → fine, loops 1 / 2 / 3 / 4 |
|---|---|---|
| DexYCB encoded | 0.93 → **0.77** | 0.94 → 0.76 / 0.74 / 0.76 / 0.77 |
| ARCTIC encoded | 0.65 → **0.57** | 0.64 → 0.54 / 0.53 / **0.51** / 0.51 |
| HO3D encoded | 1.73 → 1.56 | 1.64 → 1.59 / 1.54 / 1.55 / 1.55 |
| HOI4D encoded | 1.55 → 1.25 | 1.52 → 1.34 / 1.37 / 1.41 / 1.41 |
| DexYCB generated | 1.28 → 1.24 | 1.30 → 1.27 / 1.27 / 1.27 / 1.28 |
| ARCTIC generated | 0.89 → 0.83 | 0.90 → 0.82 / 0.81 / 0.83 / 0.82 |
| HO3D generated | 3.19 → 3.13 | 3.07 → 3.07 / 3.09 / 3.10 / 3.07 |
| HOI4D generated | 1.80 → 1.72 | 1.89 → 1.83 / 1.85 / 1.89 / 1.88 |

Contact frames (median / p90 / share under 0.5%), saved best checkpoint:

| head | generated contact | encoded contact |
|---|---|---|
| v2b | 1.08 / 4.19 / 26% | 0.69 / 2.51 / 39% |
| v2s | 1.08 / 3.94 / 26% | 0.76 / 2.66 / 36% |
| v4 | 1.17 / 3.96 / 24% | 0.84 / 2.79 / 32% |
| **v5** | **1.04** / 4.10 / 27% | **0.58** / 2.62 / **45%** |
| v5L (step 10k) | 1.10 / 4.07 / 25% | 0.66 / 2.65 / 41% |

- Unlike v4, the fine stage improves on its own coarse sweep on every set, so the surface points carry depth
  information the coarse tokens miss. On clean (encoded) shapes it is the best head so far: contact median 0.69% ->
  0.58%, 45% of contact frames under 0.5%.
- On generated shapes the gain is small: contact 1.08% -> 1.04%. The decoded first-pass surfaces are 2–5 mm from the
  truth, about the size of the precision being asked for, so at the contact they limit the fine stage.
- Looping helps a little on encoded ARCTIC (0.54 -> 0.51 at the third loop) and not elsewhere; after the first fine
  loop the answer is mostly settled.
- Next: sharpen the shapes at the contact before the fine stage. A two-round pipeline: v5 on first-pass shapes ->
  joint stage 1 pass with the exchange at that rho -> decode -> v5 again on the refined surfaces. The test is whether
  round 2 on generated shapes moves toward the encoded-shape number (0.58%).

## Full pipeline on lcd_v1: v2 vs v5, with and without refinement

DexYCB lcd_v1 contact frames (495), M3 pair + M3 stage 2, MANO fits per run (`bench_m3v5_mano`), scored with
sight-of-hand-eval `scripts/bench/score.py` (wrist-aligned, mm). "Refinement" = the stage 1 pass with the exchange
on at the head's rho (the pipeline as run so far); "no refinement" = exchange off. Runs: `bench_m3v5x_*` (exchange
off, v5 rho; the v2 and true-depth no-refinement rows rescale its object meshes about the camera centre, exact since
exchange-off outputs do not depend on r), `bench_m3v5_*` (exchange on, v5 rho), `bench_m3v2_learned_*` (exchange on,
v2 rho). Object meshes are scored from 30k area-weighted surface samples; the check against the mesh scoring of the
same v2 row gives 6.92 vs 6.90 median object CD. The v2 head in the new runs reproduces the old run's rho exactly.

Depth error on these frames: v5 median 1.15% (p90 3.6%, 45% under 1%), v2 1.33% (p90 3.5%, 41%).

| median (mean obj CD last) | hand MPJPE | hand CD | obj CD | obj F@5 | obj F@10 | contact obj F@5 | mean obj CD |
|---|---|---|---|---|---|---|---|
| true depth, refinement | 8.30 | 3.01 | 3.58 | 0.76 | 1.00 | 0.85 | 5.62 |
| true depth, no refinement | 9.40 | 3.27 | 3.71 | 0.74 | 1.00 | 0.79 | 6.02 |
| v2, no refinement | 9.40 | 3.27 | 7.05 | 0.41 | 0.74 | 0.40 | 10.93 |
| v2, refinement | 8.75 | 3.17 | 6.92 | 0.41 | 0.76 | 0.42 | 10.65 |
| **v5, no refinement** | 9.40 | 3.27 | **6.56** | **0.42** | **0.79** | 0.38 | 10.51 |
| v5, refinement | 8.60 | 3.09 | 6.84 | 0.41 | 0.77 | 0.40 | 10.42 |
| HORT | 7.92 | 3.25 | 7.54 | 0.36 | 0.69 | 0.36 | 8.59 |

Per frame (object CD): refinement - no refinement, median -0.00 (v2) and -0.01 (v5), better on 50% / 51% of frames;
at true depth -0.13, better on 61%.

- Refinement does nothing for the object at learned depth, and little even at true depth (3.71 -> 3.58). The
  exchange's value is the hand: MPJPE 9.40 -> 8.3-8.75, hand CD 3.27 -> 3.0-3.2, at any depth.
- The object error is the placement: true depth without any exchange is 3.71, every learned-depth row is 6.6-7.1.
- v5 is the best learned row on object CD (6.56, vs v2 6.92 as run so far) and every row beats HORT on median object
  CD, F@5, F@10 and contact F@5; HORT keeps the better mean object CD (8.59; ours has the heavier tail from the
  frames with large depth error) and hand MPJPE.
- The current exchange is near inert: the M3 pair model's validation loss is the same with it on and off (object
  t=0.5: 0.0544 vs 0.0546). It reads one partner point per token and cannot sense an offset, which is what correcting
  depth needs. Next: the windowed cross-attention bridge (`sight_of_hand/pair/exchange.py` AttnBridge, 5^3 partner
  cells with relative-offset encoding, zero-init), fine-tuned with rho drawn from v5's own errors
  (`s3://xray-hands/work/b0/rho_pool_v5s.parquet`) and the target at the true position inside the cube.

Depth error in stage 1 terms (DexYCB object crops: median side 240 mm at 0.9 m; 64^3 voxel 3.75 mm, 16^3 latent cell
15 mm): 1% rho = 9 mm along the ray = 2.4 voxels = 0.6 latent cell; 4% = 9.4 voxels = 2.4 cells. The decoded objects
leave 9-26 voxels to the cube faces along the ray on most frames (one of 8 at 2), so a shift of a few percent fits in
the 1.5x crop without cutting the shape.

Note: the DexYCB generated (sampled) latents exist only for val (`rho_sampled/dexycb/val`), so every head trained on
generated latents (v2s, v3*, v4, v5, v5i) saw generated shapes only from ARCTIC / HO3D / HOI4D (6.4k pairs).

## v5 + stage 1 image features (v5i)

v5 with each selected contact point also reading stage 1's own DINOv3 patch map (ViT-L/16 at 512 px on the part's
conditioning crop, 32 x 32, bilinear at the pixel the point projects to; zero-initialised projection added to the
point features before the fine self-attention). Warm start from v5 (exact at step 0), 10k steps. Contact frames
(median / p90 / share under 0.5%):

| head | generated contact | encoded contact |
|---|---|---|
| v5 | 1.04 / 4.10 / 27% | 0.58 / 2.62 / 45% |
| v5i | 1.05 / 4.00 / 28% | 0.58 / 2.43 / 45% |

No change in the median; a slightly lighter tail. Pixel-aligned image features at stage 1's resolution (patches of
about 7 mm on these crops) add little to the decoded surfaces; v5 stays the head for the pipeline.

## Attention bridge in the stage 1 exchange (bridge5), lcd_v1

Stage 1 exchange with a windowed cross-attention bridge (5^3 partner cells, relative 3D offset encoding, zero-init)
added to the point read, fine-tuned from pair_s0 with depth jitter (sigma 0.021) on DexYCB; the run hit its time limit
near step 3,700, so the step-3,000 EMA checkpoint is evaluated. Same v2 head, same s0 stage 2 LoRAs and the same
depth estimates as the point-read jitter run (rho error median 1.35% vs 1.32%). Median over 495 contact frames
(mean object CD in brackets):

| row | hand MPJPE | hand CD | obj CD | F@5 | F@10 | contact obj F@5 |
|---|---|---|---|---|---|---|
| point read + jitter (rhojit4) | 7.58 | 2.85 | 6.99 (10.03) | 0.40 | 0.76 | 0.44 |
| attention bridge + jitter (bridge5) | 7.47 | 2.78 | 7.26 (9.71) | 0.40 | 0.74 | 0.37 |
| no exchange (v2, no refinement) | 9.40 | 3.27 | 7.05 (10.93) | 0.41 | 0.74 | 0.40 |

Per frame the bridge's object CD minus the point read's: median +0.06 mm, better on 49% of frames. A wash: the
bridge does not correct the object's depth either, consistent with its validation loss (exchange on vs off level
throughout training).

## Does the exchange move the object at all? (placement vs depth error, lcd_v1)

Per frame: the object's placement error along the ray, relative to the hand (ratio of centroid distances, predicted
over GT), regressed on the depth-ratio error the pipeline used. Slope 1 = the object sits where the wrong depth puts
it; 0 = fully corrected.

| row | slope | corr | median placement error |
|---|---|---|---|
| exchange off, v2 rho (M3 model, rescaled) | 0.88 | 0.95 | 1.15% |
| point read + jitter (rhojit4) | 0.76 | 0.83 | 1.33% |
| attention bridge + jitter (bridge5) | 0.79 | 0.85 | 1.29% |
| true depth (noise floor) | | | 0.36% |

Even with the exchange off the slope is 0.88, not 1 (shape and centroid noise). The exchange closes roughly a tenth of
the remaining gap, and the bridge no more than the point read. The generated object follows the crop cube's depth;
stage 1 does not infer the shift from the hand. Rendering the shift is not the bottleneck either: given a ratio, the
object can be placed exactly by rescaling about the camera centre, which is what the no-refinement rows do.

### Centroid offset inside the crop cube

Along-ray offset of the centroid from its crop cube's centre (cube at rho_used * r_hand), generated vs GT seen in the
same cube; 64^3 voxels of that crop. Only the object's depth is jittered in training; the hand's target never moves.

| row | object offset std, generated / GT | slope gen vs GT | median abs(gen - GT) | hand: corr, median abs(gen - GT) |
|---|---|---|---|---|
| exchange off, v2 rho | 8.5 / 26.7 mm | 0.12 | 11.1 mm (3.2 vox) | 0.90, 3.2 mm |
| point read + jitter | 14.1 / 24.3 mm | 0.29 | 11.5 mm (3.3 vox) | 0.93, 2.6 mm |
| attention bridge + jitter | 14.5 / 25.5 mm | 0.28 | 12.0 mm (3.5 vox) | 0.92, 2.6 mm |
| true depth | 8.7 / 9.1 mm | 0.84 | 1.6 mm (0.5 vox) | 0.92, 2.8 mm |

The generated object is not pinned to the centre: with the exchange on it moves more (std 14 mm against 8.5) and in
the right direction (slope 0.29 against 0.12), but by about a quarter of what is needed and with enough scatter that
the error to the GT position is unchanged (11.5 mm against 11.1; the depth error alone accounts for 11.7 mm). At true
depth, where the offset comes from the image, it follows GT within 1.6 mm. The hand follows its GT offset within
about 3 mm in every row.

## Contact search on stage 2 meshes around v5 (lcd_v1, 495 frames)

`scripts/rho/contact_refine.py` on the v5 run's exchange-off stage 2 meshes (r-free, so the object can be rescaled
exactly): volumetric first-touch search (2 mm voxels) within +-4% of v5's ratio. v5 median 1.15% (p90 3.61, 25% under
0.5%); contact pick 1.65% (p90 4.88, 19% under 0.5%). Stage 2's finer surface does not pin the touch point better
than the learned head; geometric first touch on generated shapes moves the ratio away from the truth.

## Stage 1.2 grounding LoRAs (ground5), lcd_v1

Two-pass stage 1: first pass with the pair_s0 LoRAs (exchange off), the v2 head gives rho, then a separate LoRA set
(warm-started from pair_s0, with the attention bridge and the first-pass latent as input through a zero-init MLP,
trained on depth-jittered pairs, 6k steps) regenerates both parts from noise at that rho. Same v2 head, s0 stage 2
LoRAs. Median over the 491 frames all three rows completed (mean object CD in brackets):

| row | hand MPJPE | hand CD | obj CD | F@5 | F@10 | contact obj F@5 |
|---|---|---|---|---|---|---|
| point read + jitter (rhojit4) | 7.56 | 2.85 | 6.99 (9.74) | 0.40 | 0.76 | 0.44 |
| attention bridge + jitter (bridge5) | 7.46 | 2.78 | 7.36 (10.08) | 0.40 | 0.73 | 0.37 |
| **stage 1.2 grounding (ground5)** | 7.80 | 2.89 | **6.11 (9.18)** | **0.46** | **0.82** | **0.49** |

Per frame against rhojit4: object CD median -0.21 mm, mean -0.56; better on 53%, with 42% of frames gaining more
than 1 mm and 34% losing more than 1 mm. The hand is slightly worse (MPJPE +0.25 mm).

The gain is placement, not shape. Object Chamfer (median mm, 490 frames, quick scorer) as placed / centroid-aligned /
best translation: true depth 1.98 / 1.55 / 1.37, rhojit4 5.98 / 1.66 / 1.48, ground5 5.34 / 1.65 / 1.48. Once
translated onto the GT, the generated shapes are identical between the two rows and within 0.1 mm of the true-depth
row: stage 1 shape has little headroom, and the remaining object error is almost all placement. (Stage 1 IoU, 0.165 vs
0.147 against 0.60 at true depth, is placement-dominated: a 1% depth error shifts the object 2-3 voxels.) The
along-ray placement slope is 0.24 (rhojit4 0.29) and the exchange on/off validation loss was identical, so the better
placement is not learned depth correction; the second pass places the object closer to the GT centroid (10.0 vs
11.5 mm). An earlier version of this section attributed the gain to shape; the aligned Chamfer rules that out.

## Consensus-based registration (population of K = 4 stage 1 samples), contact frames

1,092 contact pairs (DexYCB 300, ARCTIC 300, HO3D 282, HOI4D 210), 4 joint samples each from the M3 paired model
(exchange off), v5 head (`rho_m3_v5s`). `build_population.py` + `population.sh`, scored by `analyse_population.py`.
Approach frames are a separate split (below, when scored). Depth-ratio error, pooled median / p90 / share under 0.5%:

| depth estimate | median | p90 | < 0.5% |
|---|---|---|---|
| single sample (4 seeds) | 1.26–1.30 | 5.05–5.33 | 24% |
| head on re-encoded single sample (control) | 1.27 | 5.18 | 24% |
| head on medoid | 1.31 | 5.08 | 25% |
| head on 50% voxel vote | 1.27 | 5.00 | 22% |
| mean over K = 2 / 3 / 4 | 1.24 / 1.24 / 1.23 | 4.94 / 4.92 / 4.93 | 25% |
| precision-weighted product, K = 4 | 1.23 | 4.91 | 25% |
| mixture peak, K = 4 | 1.24 | 5.04 | 24% |
| product over 16 hand x object pairings | 1.24 | 4.85 | 25% |

Shape IoU with GT at 64^3 (median): single sample hand 0.38 / object 0.46; medoid 0.39 / 0.47; 50% vote 0.43 / 0.50.

The vote makes better shapes (+0.05 IoU on both parts) but the head reads no better depth from them, and averaging
the depth over samples gains about 4% (1.28 -> 1.23), saturating by K = 3. The depth error is mostly shared across
samples (a bias of the generator or the head on these frames), not sampling noise. The 16 pairings add nothing over 4
joint samples, consistent with the near-inert exchange.

Uncertainty: the head's sigma is badly overconfident (the true ratio lies within +-1 sigma on 15% of frames, against
68% if calibrated); the mixture over samples gives 26%, still overconfident. The spread of the 4 samples' estimates
ranks error best (Spearman 0.39; head sigma 0.28). Selective accuracy, keeping the frames whose samples agree most:

| kept | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| median error, by sample spread | 0.73% | 0.83% | 1.04% | 1.23% |
| by head sigma | 0.73% | 0.95% | 1.11% | 1.23% |

The half of contact frames whose samples agree is under 1%.

## Does a 1:1 default leave the true placement inside the 64³ cube?

Crop records (val + train, all pairs; cube = 1.5 x the part's extent, so the object has a 10.7-voxel margin per side).
Placing the object's cube at hand depth (ratio 1:1) shifts it along the ray by 64 |1 - rho| / L_n voxels:

| set | pairs | median abs(rho - 1) | p90 | median shift (voxels) | p90 | object still inside cube at 1:1 |
|---|---|---|---|---|---|---|
| DexYCB | 27,092 | 5.3% | 13.5% | 12.4 | 35.0 | 44% |
| ARCTIC | 18,624 | 2.3% | 9.7% | 10.4 | 28.7 | 51% |
| HO3D | 6,392 | 8.6% | 18.2% | 10.2 | 27.9 | 54% |
| HOI4D | 13,737 | 12.2% | 23.1% | 25.4 | 41.7 | 11% |

Contact frames are similar (median shift 8–26 voxels). One percent of ratio is 1.1–5.2 voxels depending on the set's
cube size. A 1:1 start leaves roughly half the objects partly outside the cube and the blur band wider than the
margin, so a depth-deconvolution network still needs a coarse ratio to build its volumes around: the head's estimate
(median residual 1.2%, about 2–6 voxels) puts the ±2 sigma band inside the margin.

## Approach (hover) frames as a separate split, and touch-vs-hover discrimination

708 approach pairs (DexYCB 300, ARCTIC 229, HO3D 95, HOI4D 84), same K = 4 population and v5s head. Contact-only
numbers above are unchanged (they exclude these frames).

| depth estimate | contact median / p90 | approach median / p90 |
|---|---|---|
| single sample | 1.27 / 5.33 | 2.65 / 9.67 |
| precision-weighted product, K = 4 | 1.23 / 4.91 | 2.57 / 9.28 |
| head on 50% vote | 1.27 / 5.00 | 3.13 / 10.63 |

Per set, single sample, approach vs contact: DexYCB 2.98 vs 1.08, ARCTIC 1.38 vs 0.69, HO3D 5.15 vs 2.83, HOI4D 3.58
vs 1.37. The head is about twice as wrong when the hand is not touching (it was trained on contact geometry).

Touch-vs-hover AUROC (higher value predicts hover), pooled | DexYCB / ARCTIC / HO3D / HOI4D:

| predictor | pooled | per set |
|---|---|---|
| head sigma (one sample) | 0.78 | 0.90 / 0.69 / 0.75 / 0.87 |
| product sigma over K = 4 | 0.80 | 0.92 / 0.69 / 0.80 / 0.91 |
| seed spread of the estimates | 0.61 | 0.72 / 0.56 / 0.50 / 0.74 |

The head's sigma is a usable contact detector even though its scale is badly calibrated: its range is narrow (0.27–0.34%
of ratio; approach frames sit at the top, near 0.34%), but the ranking separates touching from hovering. The seed spread,
the better predictor of depth error, is a weak contact detector.

Confound check: is sigma only tracking difficulty? Within quartiles of depth error (matched difficulty), head sigma
still separates hover from touch: AUROC 0.68 / 0.72 / 0.79 / 0.81 (lowest to highest error), per set 0.87 / 0.68 /
0.73 / 0.84. The depth error itself predicts hover at only 0.65. The head's sigma carries contact information beyond
how hard the frame is.

## Consensus at K = 4 / 8 / 16 (300 contact frames, 75 per set)

Shape IoU vs GT (median), 50% vote over the first K samples: hand 0.429 / 0.433 / 0.435, object 0.506 / 0.510 /
0.504 (medoid of 16: 0.406 / 0.497). A 25% vote over 16 is best (hand 0.456, object 0.530). v5s head on the vote,
depth-ratio error median / p90: single sample 1.31 / 5.27, K = 4 1.26 / 4.60, K = 8 1.33 / 5.86, K = 16 1.31 / 5.52.
The vote's shape gain saturates by K = 4 and does not reach the head's depth estimate at any K.

## v2s vs v5s as touch / hover detectors (same generated samples, 1,092 contact + 708 approach)

| head | depth error contact / approach (median) | AUROC pooled | DexYCB / ARCTIC / HO3D / HOI4D | within error quartiles | sigma 5th–95th pct |
|---|---|---|---|---|---|
| v2s | 1.20 / 2.63 | 0.77 | 0.91 / 0.66 / 0.73 / 0.90 | 0.72 | 0.44–4.9% |
| v5s | 1.27 / 2.65 | 0.78 | 0.90 / 0.69 / 0.75 / 0.87 | 0.75 | 0.25–0.34% |

v2 detects contact as well as v5 and its sigma has a usable range, so the coarse stage can be v2 alone; v5's surface
stage adds little on generated shapes (contact 1.04 vs 1.08 earlier, 1.27 vs 1.20 here).

## cons4: 4-sample consensus as the grounding input (lcd_v1, 490 common frames, MANO fits)

First pass = 4 seeds, 50% voxel vote, re-encoded; then the ground5 stage 1.2 pass at the v2b depth.

| row | hand MPJPE | obj CD median | obj CD mean | obj F@5 | obj F@10 | contact F@5 |
|---|---|---|---|---|---|---|
| rhojit4 | 7.53 | 6.98 | 9.73 | 0.402 | 0.767 | 0.441 |
| ground5 | 7.79 | 6.10 | 9.17 | 0.462 | 0.817 | 0.487 |
| cons4 | **7.13** | **5.84** | 9.48 | **0.475** | **0.855** | **0.492** |

A small further gain on the median frame and on F@10 (+4 points), hand MPJPE -0.66 mm; the mean CD is slightly worse
(a few frames regress), and cons4 beats ground5 on 52% of frames. Consensus and grounding mostly solve the same
problem; together they are the best row so far.

## DexYCB vote-retrain pilot (v2 head from the v2 part of v5s; 6k steps on 2,000 generated DexYCB train pairs)

Median |rho_hat/rho - 1| (%) on the 300 DexYCB contact val frames; p90 in brackets.

| head | single-sample input | 4-vote input |
|---|---|---|
| init (v2 part of v5s) | 0.98 (3.90) | 1.12 (3.59) |
| fine-tuned on single samples | 0.98 (3.66) | 1.11 (3.42) |
| fine-tuned on 4-vote shapes | **0.95** (3.84) | 1.02 (3.54) |

The gap did not close (target was <= 0.7, the GT-shape level for DexYCB contact). Fine-tuning on generated shapes
moves the median by at most 0.03 points and trims p90 a little. Vote shapes are a worse head input than one sample
(1.12 vs 0.98 before fine-tuning, 1.02 vs 0.95 after): the vote smooths away surface detail the sweep keys on. The
coarse head stays v2 on one sample; consensus stays in the grounding pass (cons4), where it helped.

## s0ghost: ghost-conditioned stage 1.2 (partial, object only)

pair_s0_ghost: ground5 + GhostNet (3.3M; self + hand-object cross-attention, zero-init injection at the DiT input and
every 4th block), 3,000 steps from ground5. Eval as cons4 plus `--ghost-sigma 2.9` (v2b sigma x 2.9, the calibrated
temperature). The RunPod balance ran out mid-eval (13:30 UTC), so this covers the 310 lcd_v1 frames that shards 1-3
had saved (shard 0 had failed on a transient model-download rate limit). MANO fits were not run: object metrics only,
same 310 frames.

| row | obj CD median | obj CD mean | obj F@5 | obj F@10 |
|---|---|---|---|---|
| ground5 | 6.13 | 9.21 | 0.457 | 0.830 |
| cons4 | 5.94 | 9.39 | **0.487** | 0.861 |
| ghost | **5.80** | **8.98** | 0.484 | **0.890** |

ghost vs cons4: median per-frame CD difference -0.01 mm, mean -0.41 mm, better on 52% of frames. The gain is in the
tail (mean CD, F@10 +3 points) rather than the median frame: the ghost cuts some of cons4's large misses. Modest, and
not yet confirmed on the full set or with hand / contact metrics.

## Learned-depth rows vs HORT / HOISDF (lcd_v1, same scorer, common frames)

489 frames (all rows; s0 DexYCB model):

| row | hand MPJPE | obj CD median | obj CD mean | obj F@5 | obj F@10 | contact F@5 |
|---|---|---|---|---|---|---|
| ours, true depth | 8.28 | 3.59 | 5.63 | 0.76 | 1.00 | 0.85 |
| rhojit4 (v2 depth) | 7.51 | 6.96 | 9.64 | 0.40 | 0.77 | 0.44 |
| ground5 | 7.77 | 6.08 | 9.08 | 0.46 | 0.82 | 0.49 |
| **cons4** | **7.12** | **5.83** | 9.43 | **0.48** | **0.86** | **0.49** |
| HORT | 7.93 | 7.54 | **8.58** | 0.36 | 0.69 | 0.37 |
| HOISDF | 8.10 | 9.52 | 11.90 | 0.29 | 0.57 | 0.24 |

cons4 beats HORT's object CD on 62% of frames. On the 309 frames the partial ghost eval covers: ghost obj CD 5.80 /
mean 8.90 / F@10 0.89 vs cons4 5.92 / 9.32 / 0.87 vs HORT 7.80 / 8.91 / 0.67; ghost beats HORT on 65% of frames and
ties it on mean CD.

## Known object dimensions as a depth prior (lcd_v1, CPU, on the cons4 outputs)

Idea (user): if the object's real dimensions are known (looked up, as an agent would for a named product), depth
along the ray follows from size: rescaling the generated object about the camera centre keeps its projection and
changes only its depth, so pick the scale at which its size matches the real one. No template shape, no pose.

- Size measure: sorted PCA extents (0.5–99.5 percentile) of the object's surface points; the reference uses the same
  measure on the YCB model (an axis-aligned box against a trimmed PCA box is biased by a constant 4.9%, so the
  measure must match; with a product lookup this is a one-time calibration). Scale = ratio of the extent-vector norms.
- Gate: use the size estimate only where it agrees with the learned depth within 5% (77% of frames), else keep the
  learned depth. The generated shape's size is usually right (median 0.9% off) but sometimes far off (p90 10%:
  occluded or wrong completions), so it cannot be used alone.

Depth-ratio-equivalent error on the object centroid, cons4 frames: learned 1.08 median / 3.50 p90; size alone
0.87 / 12.4; gated (5%) **0.75 / 3.29**.

| row (493 frames) | obj CD median | obj CD mean | obj F@5 | obj F@10 | contact obj F@5 |
|---|---|---|---|---|---|
| cons4 (learned depth) | 5.86 | 9.45 | 0.474 | 0.855 | 0.494 |
| size prior alone | 5.01 | 48.8 | 0.538 | 0.953 | 0.551 |
| size prior, 3% gate | 4.94 | 8.99 | 0.557 | 0.939 | 0.675 |
| **size prior, 5% gate** | **4.80** | 8.83 | **0.568** | **0.962** | **0.685** |
| HORT | 7.54 | **8.57** | 0.360 | 0.688 | 0.365 |
| ours at true depth (489 frames) | 3.59 | 5.63 | 0.76 | 1.00 | 0.85 |

The gated row closes about half the remaining gap to true depth on the median frame and most of it on F@10, and
contact F@5 jumps 0.49 -> 0.69. Caveats: the gate width was picked on these frames (3 values tried); the reference
dims come from the YCB models rather than a real lookup; hand metrics are unchanged (the hand is not rescaled).
Script: `scripts/rho/analysis/sizefit_v1.py` (first version; the like-for-like measure and gate are in this section).

### Stratified by occlusion

Occlusion = share of the object's silhouette hidden by the hand, from the GT meshes (z-buffered point splats at
320x240; no frame is truncated by the image edge). Median 13%, quartiles 4% / 30%. Depth-ratio-equivalent error (%) on
the cons4 frames, and median object CD (mm):

| occlusion | n | learned median / p90 | size median / p90 | size within 2% | CD learned | CD size | CD gated | CD HORT |
|---|---|---|---|---|---|---|---|---|
| 0–5% | 140 | 1.40 / 3.7 | 0.88 / 6.5 | 71% | 6.74 | 4.76 | 4.80 | 7.84 |
| 5–10% | 69 | 0.79 / 3.5 | 0.75 / 11.2 | 70% | 4.66 | 4.36 | 4.24 | 7.70 |
| 10–20% | 98 | 0.89 / 3.4 | 0.81 / 11.0 | 73% | 5.01 | 4.86 | 4.21 | 7.93 |
| 20–30% | 59 | 1.15 / 3.2 | 1.01 / 15.2 | 71% | 4.45 | 4.24 | 4.10 | 7.99 |
| 30–40% | 50 | 1.11 / 3.1 | 0.49 / 6.6 | 80% | 6.59 | 4.56 | 4.74 | 7.67 |
| 40–60% | 60 | 1.10 / 3.4 | 1.80 / 34 | 57% | 6.74 | 9.33 | 6.85 | 6.12 |
| 60–100% | 17 | 1.03 / 3.6 | 3.01 / 15 | 41% | 6.69 | 13.09 | 8.72 | 7.47 |

- The learned head is flat in occlusion (Spearman -0.05); if anything it is worst on the least occluded frames
  (fingertip grasps give it little contact to key on).
- The size fit holds up to ~40% occlusion and breaks above it: the median jumps (0.5 -> 1.8 -> 3.0%) and the share
  within 2% falls from 70-80% to 57% and 41%. Above 40% HORT is the best row on median object CD.
- Below 40% the size fit still has a heavy tail at every occlusion level (p90 6-15%), so occlusion is not the main
  cause of bad sizes; the agreement gate does most of the work. Both together (size fit only where occlusion < 40% and
  it agrees with the head within 5%): depth error median 0.77 / p90 3.11, CD median 4.69 / mean 8.64 (gate alone 0.75
  / 3.29, 4.80 / 8.83). Occlusion thresholds picked on these frames, and occlusion here is from GT; at test time it
  would be 1 - (modal mask area / projected area of the generated amodal object), which needs no VLM.

## Oracle: depth ratio from a known contact map (lcd_v1, CPU)

Ceiling for a contact-predicting registration head (design B: per-point gap prediction, ratio read out of it). Take
the cons4 outputs (predicted MANO hand, generated object at learned depth), mark the hand vertices that touch in the
ground truth (within 5 mm of the GT object), and search the object's scale about the camera (= its depth along the
ray) for the one where those vertices touch the generated object and the rest do not penetrate (mean contact
distance + 0.2 x penetration under 2 mm; 61 coarse + 25 fine candidates over ±15%). Error is against the scale that
puts the generated object's centroid on the GT centroid. 493 frames (all with >= 3 contact vertices).

| | learned depth (cons4) | oracle contact map |
|---|---|---|
| median / p90 (%) | 1.08 / 3.50 | **0.70 / 2.88** |
| 3–10 contact vertices (14 frames) | 2.27 | 1.09 |
| 10–30 (112) | 1.31 | 0.83 |
| 30–80 (211) | 0.97 | 0.63 |
| 80+ (156) | 1.07 | 0.74 |
| occlusion < 20% / 20–40% / > 40% | 1.07 / 1.11 / 1.08 | 0.67 / 0.86 / 0.60 |

A perfect binary contact map gets about as far as the gated size prior (0.70 vs 0.75 median) without known object
dimensions, and unlike the size fit it does not break under occlusion (0.60 above 40%). It helps most where the head is
worst: light touches with few contact vertices (2.27 -> 1.09). The floor is set by the predicted hand pose and the
generated shape, which the oracle cannot fix. A learned map will land between the two columns; predicting gaps rather
than binary contact should also cover hover frames, which this oracle leaves out. Script:
`scripts/rho/analysis/contact_oracle.py`.

### Same oracle, scored on relative placement (what the wrist-aligned benchmark sees)

Reference = the scale that puts the object at its GT offset from the predicted wrist. Depth error, %:

| | median | p90 |
|---|---|---|
| learned depth (cons4) | 1.24 | 3.79 |
| oracle contact, predicted hand | 0.77 | 3.39 |
| oracle contact, GT hand (moved to the predicted wrist) | **0.37** | **1.70** |

With the true hand pose and contacts the object lands within 0.37% (2–3 mm along the ray); what is left is the
generated object's shape and the 5 mm contact threshold. Our predicted hand roughly doubles it: its contacting
fingertips sit a few mm off. Flat across occlusion in every column. Script: `scripts/rho/analysis/contact_oracle_rel.py`.

## v6: gap head (design B) — registration read out of predicted contact

Motivation: the contact oracle above (0.70 median with a perfect binary contact map, 0.37 with the GT hand), and the
fact that the v2 head already separates touch from hover (AUROC 0.77) without being trained to. v6 makes contact an
explicit, supervised output and derives the depth ratio from it.

- Backbone and coarse sweep: v2 exactly (warm start from `rho_m3_v5s`; its sweep output is checked equal on CPU).
- Points: the decoded surface points v5 already uses (`rho_points_v1` cache), 384 per part, embedded as in v5
  (latent at the point, normal, ray geometry in the hand frame, its coarse token; v5's weights carried over).
- Gap head: 2 joint self-attention layers over both parts' points with no relative 3D position (content and ray
  direction only, so a point can see that it overlaps the other part in the image but not how far apart they are),
  then per point a predicted gap to the other part's surface (mean in [0, cap] and an sd). Units: 100 x gap / hand
  depth (1.0 ~ 6 mm at 0.6 m), clipped at 4.
- Readout: at each of the 31 sweep candidates the actual gaps of the decoded shapes placed at that ratio are computed
  (no gradient; hand points to the nearest of 2,048 object surface points and back) and scored under the predicted
  gaps (Gaussian log-likelihood, mean over points, learned temperature). Added to the sweep logits, softmax ->
  posterior over the ratio -> (mu, sigma) as in v2. Untrained gaps start with sd 2.0 so they barely move the sweep.
- Contact out: per point P(gap < 1.0) under the depth posterior (sum over candidates of posterior x actual contact),
  and from the predicted gap alone; frame touch score = max over hand points.
- Loss: v2's (coarse NLL + sweep CE + NLL) + the same CE + NLL on the gap posterior + Gaussian NLL of the true-ratio
  gaps (labels from the shapes the head sees, placed at the true ratio; noisy on generated shapes, still signal).
- Eval adds: gap MAE, point contact F1, touch/hover AUROC from the touch score, and the sweep-only error for an
  in-run comparison with v2.
- 8.9M parameters. `scripts/rho/jobs/launch_v6.sh`: v5s's data mix, 20k steps, one RTX 6000 Ada (~2.5 h).

### v6 result: contact is learned well, depth does not move

`rho_m3_v6s`, 20k steps on an L40S (~2.4 h). Median |ρ̂/ρ − 1| (%) at the best step by the generated-val select
metric (8k; the last step is within noise), against v5s (its fine stage) and v6's own internal v2 sweep:

| val set | v5s | v6 sweep (in-run) | v6 gap readout | p90 v5s / v6 | gap MAE | point contact F1 |
|---|---|---|---|---|---|---|
| DexYCB encoded | **0.77** | 0.93 | 0.93 | 4.17 / 4.21 | 0.43 | 0.71 |
| ARCTIC encoded | **0.57** | 0.65 | 0.64 | 3.73 / 4.10 | 0.45 | 0.86 |
| HO3D encoded | **1.56** | 1.68 | 1.64 | 6.78 / 6.42 | 0.37 | 0.62 |
| HOI4D encoded | **1.25** | 1.44 | 1.42 | 5.42 / 5.87 | 0.19 | 0.61 |
| DexYCB generated | 1.24 | 1.25 | 1.25 | 5.42 / 5.39 | 0.44 | 0.66 |
| ARCTIC generated | 0.83 | 0.88 | 0.86 | 5.13 / 5.02 | 0.48 | 0.83 |
| HO3D generated | 3.13 | 3.00 | **2.98** | 8.35 / 8.33 | 0.37 | 0.46 |
| HOI4D generated | 1.72 | 1.78 | 1.78 | 6.55 / 6.35 | 0.21 | 0.65 |

- The gap head learns: predicted gaps are off by 0.2–0.5 units (about 1–3 mm) and per-point contact F1 is 0.6–0.86.
- The readout barely uses it: v6's answer sits within 0.04 points of its own sweep, and the learned likelihood weight
  stayed near its initial value (0.75). On generated shapes, the target that matters, v6 ties v5s; on encoded shapes
  v5's surface sweep is still better.
- Likely why: the predicted gaps are inferred from the same features as the sweep (no new information), and a mean
  per-point likelihood over 768 points is weakly peaked over a ±15% window. The oracle gain needed the TRUE contacts.
- Touch/hover AUROC from the posterior contact is 0.97–0.996, but it is computed against labels from the same decoded
  shapes the readout places, so it mostly says the depth is close; it is not comparable to v2s's 0.77 (GT meshes).
- Conclusion: contact as an explicit, calibrated output is a usable by-product; it does not close the depth gap.

### v6 contact, measured (generated DexYCB val, 2,336 pairs; artifact "v6 contact: metrics and figures")

Labels = the generated shapes placed at the true depth, points within 1.0 unit (~6 mm). Hand points:

| | v6 posterior contact | predicted gaps alone | no gap head (placed at sweep depth) |
|---|---|---|---|
| F1 at 0.5 / best threshold | 0.65 / 0.66 | 0.10 / 0.43 | 0.65 |
| point AUROC | 0.97 | 0.91 | 0.82 (binary) |
| touch vs hover AUROC | 0.99 | 0.98 | 0.96 (binary) |
| F1, depth error < 1% / 1–3% / > 3% | 0.84 / 0.51 / 0.25 | 0.51 / 0.39 / 0.25 | 0.86 / 0.51 / 0.24 |

Contact accuracy is set by depth accuracy (1% of hand depth is the contact threshold), and v6's hard contact calls are
the same as placing the shapes at the sweep depth and measuring. The gap head's own prediction is informative without
any placement (AUROC 0.91) but diffuse (it finds the contact region, not the points), which is why it does not sharpen
the depth. Scripts: `scripts/rho/analysis/v6_contact_eval.py`, `v6_contact_figs.py`; figures in `docs/v6_contact_figs/`.

### Snapping to predicted contacts on confident grasps (CPU, same 2,336 pairs)

Fair touch/hover baseline on the same frames: v2-style depth + measured minimum gap 0.949 AUROC; the gap head's own
prediction (no placement) 0.977. Snapping: on frames the gap head calls touching, re-solve the ratio (±5% around v6)
so the 20 most-confident hand contact points touch the object surface without penetration. Median depth error (%):

| gate (touch score) | frames | truly touching | v6 | snapped, predicted contacts | snapped, true contacts |
|---|---|---|---|---|---|
| > 0.3 | 53% | 84% | 1.02 | 2.00 | 0.83 |
| > 0.5 | 15% | 93% | 0.95 | 1.86 | 0.64 |
| > 0.7 | 2% | 97% | 0.84 | 1.98 | 0.53 |

Predicted contacts are confident about WHETHER the hand touches but too diffuse about WHERE: snapping to them doubles
the error. With the true contact points the same snap helps (0.64), as the oracle showed. Script:
`scripts/rho/analysis/v6_snap.py`.

## Honest benchmark summary: means and medians, by grasp firmness (lcd_v1, 492 common frames)

Grasp firmness = GT hand vertices within 5 mm of the object (light 3–30: 126 frames, medium 30–80: 210, firm 80+: 156).
Ours = cons4 (learned depth); +size = gate5. Earlier headline tables quoted the hand MPJPE as a median; the mean
reverses the comparison.

| | ours | +size | HORT | HOISDF |
|---|---|---|---|---|
| hand MPJPE mean / median (mm) | 11.2 / 7.1 | same | **9.1** / 7.9 | 9.8 / 8.1 |
| hand PA-MPJPE mean (mm) | 7.2 | same | **4.6** | 5.2 |
| object CD mean / median (mm) | 9.4 / 5.8 | 8.8 / **4.8** | **8.6** / 7.5 | 11.9 / 9.5 |
| object F@5 / F@10 (mean) | 0.52 / 0.74 | **0.59 / 0.78** | 0.40 / 0.68 | 0.34 / 0.59 |
| contact F@5, hand / object (mean) | **0.66** / 0.51 | 0.66 / **0.59** | 0.60 / 0.42 | 0.59 / 0.31 |
| hand MPJPE mean: light / medium / firm | 8.5 / 9.6 / 15.5 | same | 8.5 / 8.9 / **9.8** | 9.1 / 9.0 / 11.6 |
| object CD mean: light / medium / firm | 9.2 / 10.5 / 8.1 | 8.9 / 10.8 / **6.1** | 9.9 / **7.3** / 9.3 | 14.2 / 10.4 / 11.9 |

- We win the typical case on the object (median CD, F-scores, 62% of frames) and on contact.
- HORT wins mean object CD narrowly (fewer catastrophic object failures) and clearly wins hand articulation
  (PA-MPJPE 4.6 vs 7.2), most of all on firm grasps where the object hides the fingers (hand MPJPE 15.5 vs 9.8 mm).
- Our hand is generated (stage 2 + MANO fit); the hand error is not depth (true depth is worse on firm grasps, 19.5).

## Multi-view stock Pixal3D: relative depth with calibrated views (Dec 24)

Question: does a second calibrated camera fix the relative hand-object depth that every monocular signal leaves at about
1%? Stock Pixal3D multi-view stage 1 (`*_mv` checkpoints, no training, no adapters), 80 DexYCB s0 test contact frames
(one per sequence first), V = 1, 2, 4 synced views, 2 seeds each (`scripts/mv/mv_depth_test.py`, job mv_depth_v1).
One look-at cube around hand + object (oracle placement and size), view 0 the camera that sees most of both parts,
view 1 the one closest to 60 degrees from it (median 56), GT modal matte. Metric: on view 0's rays, generated front
surface minus GT front surface per part (median over 4 px bins), relative error = object offset minus hand offset,
as % of hand depth (comparable to the registration head's |rho_hat/rho - 1|). Checked before the run: voxelized GT 0.09%,
a 10 mm object shift reads 8.6 mm, a solid block 9.7%. (A first metric that split voxels by all 8 cameras' masks scored
a solid block at 1.6%: it carves the visual hull; dropped.)

| Views | median % | mean % | p90 % | < 1% | median mm | seed spread (mm) |
|---|---|---|---|---|---|---|
| 1 (MV weights, one image) | 3.16 | 4.30 | 9.91 | 16% | 23.5 | 16.6 |
| 2 | 0.70 | 1.14 | 2.41 | 63% | 5.0 | 1.6 |
| 4 | 0.44 | 0.67 | 1.32 | 84% | 3.2 | 0.7 |

For reference, the learned registration head (monocular) is 1.24% median on generated DexYCB val, and true contacts
with the true hand give 0.37% (contact oracle). Two views, zero-shot, already beat the trained monocular head and stop
the seeds disagreeing; four views get close to the contact oracle. The second view's angle matters little in 40-90
degrees (0.73 / 0.71 / 0.51% for 40-55 / 55-70 / 70+). Caveats: oracle cube; single-view row uses the MV weights;
part offsets include the voxel half-cell, which cancels in the difference.

### Depth sensor on the same frames (Dec 24)

The RealSense D415 aligned depth of the main camera, back-projected and scored with the same metric on the same 80
frames (`scripts/mv/sensor_depth_test.py`, CPU job sensor_depth_v1). A synthetic perfect sensor scores 0.03%.

| Depth source | median % | mean % | p90 % | < 1% | median mm |
|---|---|---|---|---|---|
| 1 view (MV weights) | 3.16 | 4.30 | 9.91 | 16% | 23.5 |
| learned registration (monocular, generated DexYCB val, reference) | 1.24 | — | — | — | — |
| RealSense depth | 0.88 | 0.96 | 1.89 | 59% | 6.2 |
| 2 calibrated views | 0.70 | 1.14 | 2.41 | 63% | 5.0 |
| 4 calibrated views | 0.44 | 0.67 | 1.32 | 84% | 3.2 |

The sensor is about as good as two views (better median than the learned head, worse than two views on the median,
better tail), even though DexYCB's GT was fitted partly to this depth (which flatters it). Its absolute offset to GT is
larger on the hand (median 7.5 mm) than the object (3.1 mm): finger edges and thin structures. Holes are small at the
median (3% hand, 2% object pixels) but over 10% on 11% / 14% of frames. Sensor and two-view errors are nearly
uncorrelated (r = 0.19; the sensor wins 41% of frames), so the two would combine.

## Held-out benchmark v2: the single M3 model vs HORT (Dec 25)

Every usable val contact frame of HO3D (303) and HOI4D (230), 300 of ARCTIC (21 sequences), from sequences M3 never
trained on (keys s3://xray-hands/work/m3/eval_m3val_v2, GT s3://xray-hands/eval/m3_heldout_v2/<ds>/gt.npz). Ours = one
model everywhere: m3r_pair + M3 stage 2 + v2b registration head, learned (monocular) depth, exchange on, MANO fit to
the predicted hand; GT boxes + jitter and GT modal matte. HORT: GT boxes, its own WiLoR hand. mm; scored with the
DexYCB scorer unchanged (launch: scripts/m3/jobs/launch_heldout_v2.sh).

| | HO3D ours | HO3D HORT | HOI4D ours | HOI4D HORT | ARCTIC ours | ARCTIC HORT |
|---|---|---|---|---|---|---|
| hand MPJPE mean / median | 12.7 / 9.0 | **3.8 / 3.4** | **10.9 / 8.1** | 24.6 / 22.4 | 17.3 / **11.7** | **15.4** / 12.6 |
| hand PA-MPJPE mean | 6.7 | **2.5** | **6.6** | 8.9 | 8.9 | **6.4** |
| object CD mean / median | 12.1 / 8.7 | **8.6 / 6.9** | **10.6 / 6.5** | 20.9 / 17.6 | **16.3 / 9.9** | 30.1 / 23.1 |
| object F@5 / F@10 | 0.41 / 0.63 | **0.42 / 0.70** | **0.49 / 0.71** | 0.23 / 0.40 | **0.38 / 0.60** | 0.16 / 0.32 |
| contact F@5 hand / object | 0.53 / 0.43 | **0.90 / 0.55** | **0.52 / 0.46** | 0.23 / 0.16 | **0.40 / 0.33** | 0.35 / 0.19 |
| ours better per frame (hand / object) | 4% / 43% | | 96% / 77% | | 55% / 79% | |
| learned rho error median / mean / p90 % | 2.45 / 3.22 / 6.62 | | 1.49 / 2.07 / 4.25 | | 0.73 / 1.49 / 3.21 | |

Reading it honestly:
- HO3D favours HORT by contamination: our HO3D val sequences are carved from HO3D's official train split, which WiLoR
  (HORT's hand) trained on; 3.4 mm median MPJPE is train-set accuracy. HO3D is also our worst depth set (rho 2.45%).
- HOI4D: a clear win on every metric, but M3 trained on other HOI4D sequences and HORT never saw HOI4D, so part of the
  gap is domain familiarity.
- ARCTIC (M3 trained on other ARCTIC sequences; HORT's ARCTIC exposure not checked): objects
  are a large win (CD median 9.9 vs 23.1, F@10 0.60 vs 0.32), contact a win, hands split (median ours, mean and
  PA-MPJPE HORT).
- Open issue: our hand-object penetration on ARCTIC is high (max depth median 2.6 mm, > 5 mm on 37% of frames, vs
  0.1-0.3 mm mean on HO3D / HOI4D). Unverified hypothesis: articulated objects (open boxes, laptops) reconstructed
  closed. HORT's penetration is not scored, so no comparison.

### HO3D with the depth sensor (Dec 25)

Same model and frames, `--obj-depth sensor` (scripts/pair/eval_pair.py, sensor_rho): the first pass's front surfaces
are scale-registered to HO3D's aligned depth along shared rays (depth from raw HO3D_v3.zip, (R + 256 G) x 0.000125 m,
checked against the GT hand front surface: within 4 mm median). Synthetic perfect depth recovers rho to 0.4%. HOI4D (depth
videos not in our copy) and ARCTIC (RGB only) have no sensor depth.

| HO3D (303) | learned (monocular) | sensor | HORT |
|---|---|---|---|
| rho error median / mean / p90 % | 2.45 / 3.22 / 6.62 | 1.61 / 2.32 / 4.89 | |
| object CD mean / median | 12.1 / 8.7 | **7.4 / 5.6** | 8.6 / 6.9 |
| object F@5 / F@10 | 0.41 / 0.63 | **0.56 / 0.78** | 0.42 / 0.70 |
| contact F@5 hand / object | 0.53 / 0.43 | 0.58 / 0.52 | **0.90 / 0.55** |
| hand MPJPE mean / median | 12.7 / 9.0 | 11.2 / 8.1 | **3.8 / 3.4** |

With the sensor, our object reconstruction beats HORT on HO3D (mean and median CD, F@5, F@10; better on 62% of frames)
even though HO3D favours HORT (its hand model trained on these sequences); sensor beats learned on 72% of frames for
the object. The hand stays HORT's on HO3D. Sensor holes: 6-7% of part pixels at the median; 1% of frames fell back.

## Dec 25–26: OakInk unseen objects, WiLoR hands, sensor / rendered depth, ghost loop, seed spread, depth averaging

All rows are the single M3 model (stage 1 `m3r_pair` step 30k, stage 2 `m3r_hand_512` / `m3r_obj_512`, head
`rho_m3_v2b`) unless stated. Score tables: `s3://xray-hands/work/bench/scores_dec26/` (rows.parquet per row set); analysis and launch scripts in `scripts/bench/analysis/` (scratch paths inside).

### OakInk-Image v2, unseen objects (298 frames, 100 objects none in training; one random camera per sequence)

Built with `scripts/m3/build_oakink.py` (multi-disk zip reader `scripts/m3/splitzip.py`), boxes and CPU obj_geo
(`scripts/m3/obj_geo_cpu.py`), GT `s3://xray-hands/eval/m3_heldout_v2/oakink/gt.npz`. Rendered depth: GT hand + object
ray-cast to a uint16 mm PNG (`scripts/m3/render_depth.py`), fed to the sensor path; it is noise-free, an upper bound for
a real sensor.

| row | hand MPJPE med | obj CD med / mean | F@5 / F@10 | contact F@5 obj / hand |
|---|---|---|---|---|
| ours, learned (monocular) | 9.28 | 9.45 / 15.31 | 0.38 / 0.59 | 0.37 / 0.54 |
| ours, rendered depth | **8.70** | **5.89 / 10.25** | **0.53 / 0.76** | **0.49 / 0.56** |
| WiLoR hand at our wrist | 14.12 | 10.15 / 15.80 | 0.37 / 0.57 | 0.36 / 0.36 |
| HORT | 14.12 | 8.13 / 10.61 | 0.39 / 0.63 | 0.37 / 0.36 |

- Monocular: better hand (better on 69% of frames) and hand contact; object CD worse (better on 45% of frames).
  The object deficit is the ρ tail: frames with ρ error < 1% (n 87) beat HORT 5.7 vs 6.3 mm (62% of frames); > 4%
  (n 49, 16%) 28.8 vs 9.3 (12%). corr(obj CD, ρ error) = 0.48.
- With depth, every metric beats HORT, mean included (better on 64% of frames): the generated shapes are good on unseen
  objects; the monocular gap is registration.

### DexYCB with the real depth sensor (lcd_v1, 495 frames; aligned_depth_to_color from the raw tarballs)

| row | hand MPJPE med | obj CD med / mean | F@5 / F@10 | contact F@5 obj |
|---|---|---|---|---|
| learned (monocular) | 8.75 | 6.90 / 10.64 | 0.47 / 0.70 | 0.46 |
| sensor | 8.36 | **5.33** / 23.28 | 0.55 / 0.75 | 0.54 |
| sensor, gated by agreement with learned (≤ 5%) | — | 5.33 / **9.19** | **0.56 / 0.77** | **0.55** |
| HORT | 7.92 | 7.54 / 8.59 | 0.40 / 0.68 | 0.42 |

- 42 frames have sensor ρ error > 5%, 38 of them from two of the eight cameras (841412060263: 27, 839512060362: 11);
  the other six cameras are clean. A depth-quality problem at those viewpoints.
- Gate: use the sensor ρ unless it differs from the learned ρ by > 5% (87% of frames use the sensor). 3–8% thresholds
  behave alike, but the threshold was picked on these frames: confirm on validation.

### WiLoR hand in place of the generated hand (`--hand-from`)

WiLoR in-camera hands (from the HORT dumps) encoded with the TRELLIS ss encoder into the hand slot. WiLoR's absolute
depth is off by a median ~50 mm, so its mesh is moved to the oracle hand distance like ours. Raw, its lateral wrist error
(median 10.2 mm vs 5.1 for our MANO fit) drags the object at wrist alignment; translating it so its wrist sits on our
fit's wrist ("aligned") fixes that.

| DexYCB (495) | hand MPJPE med / PA mean | obj CD med / mean | F@5 / F@10 | contact obj |
|---|---|---|---|---|
| ours | 8.75 / 7.39 | 6.90 / 10.64 | 0.47 / 0.70 | 0.46 |
| WiLoR raw | 7.93 / 4.63 | 8.03 / 10.82 | 0.37 / 0.65 | 0.38 |
| WiLoR aligned | **7.93 / 4.63** | **6.31** / 9.65 | **0.50 / 0.73** | **0.49** |
| HORT | 7.92 / 4.63 | 7.54 / **8.59** | 0.40 / 0.68 | 0.42 |

Best monocular DexYCB row. On OakInk WiLoR's hand is worse than ours (14.1 vs 9.3) and the swap hurts the object too:
WiLoR's edge is in-domain. Our generated hand is the better choice out of domain.

Ablation: which hand to register with. ρ error, the head reading the encoded WiLoR hand vs our generated hand:

| set | ρ err median WiLoR / generated | mean | > 4% | WiLoR ρ better |
|---|---|---|---|---|
| DexYCB (495) | **1.06** / 1.33 | **1.60** / 1.80 | 7% / 8% | 54% |
| OakInk (297) | 1.99 / **1.67** | 2.62 / **2.34** | 21% / **16%** | 44% |

What drives it is the hand's global pose, not its articulation:
- Articulation barely matters: per-frame ρ-error difference vs PA-MPJPE difference, Spearman 0.06 (DexYCB) / 0.07
  (OakInk). On OakInk the two hands' PA-MPJPE is nearly equal (5.98 vs 5.78) yet WiLoR's ρ is worse.
- Global pose matters: vs MPJPE difference (wrist-aligned, no rotation / scale fit) Spearman 0.14 / 0.19. On OakInk,
  frames where WiLoR's MPJPE is > 3 mm worse than ours (170 of 296) have WiLoR ρ better on only 38% (median 2.36 vs
  1.67); where WiLoR is > 3 mm better (55), WiLoR wins 55% (1.41 vs 1.81). DexYCB shows the same pattern (59% / 43%).
- Reading: the head places the object by how the two parts' surfaces sit relative to each other. A hand rotated or
  scaled wrongly relative to the image puts the contact surfaces in the wrong place, and the head slides the object to
  match. Our generated hand comes from the same image through the same model and crop geometry as the object, so the two
  parts agree with the image and with each other. WiLoR is a separate network: in-domain (DexYCB, which it trained on)
  its global pose is accurate and its clean mesh resembles the encoded GT shapes the head was trained on, so it
  registers better; out of domain its global pose drifts (MPJPE 14.1 vs 9.3) and registration suffers.

### Exchange / bridge: what refinement does at learned depth

Exchange on vs off at learned depth: object CD −0.00 mm median (50% of frames better); bridge5 +0.06 mm. The refinement
moves the object toward the true depth by ~0.1 of the needed shift (placement slope 0.88 → 0.76–0.79) and the validation
loss is equal on/off. It helps the hand (MPJPE 9.40 → 8.3–8.75). The contribution is neural registration (+ sensor),
the generative prior fine-tuned on M3, and contact from meshes — not the joint lift.

### Why a finer sweep does not help

The v2 sweep (31 candidates over ±15%, soft-argmax) is already a fixed point: 151 candidates at 0.2%, a second fine pass,
and re-centring all give the same error (0.69% contact median). The scorer is smooth in ρ and its peak is already found
to well under 1%; the limit is what it sees (8^3 tokens per part, generated surfaces 2–5 mm off), not how it is
searched. v4 (fine tokens) was worse than its coarse sweep; v5 (decoded surface points) helped only on clean shapes.

### Ghost + registration loop (`--loop-rounds 2`, s0 DexYCB model, cons4 + ghost σ 2.9)

Round 1 is the ghost eval (completes the partial run above); round 2 re-runs the head on round 1's refined latents and
refines again at that ρ. ρ on 412 frames:

| estimate | median | mean | > 4% |
|---|---|---|---|
| round 0 (first guess) | **1.06%** | **1.59%** | **9%** |
| round 1 (head on refined shapes) | 1.59% | 1.99% | 11% |
| round 2 | 1.66% | 2.08% | 13% |

The head drifts on refined shapes (it was trained on first-pass stage 1 latents). The loop is a dead end with this
head; it would need one trained on refined latents. Round 2 MANO fits were not completed (115 frames).
Round 1 = the full ghost eval (488 common lcd_v1 frames, MANO fits, s0 DexYCB model; hand MPJPE is the mean):

| row | hand MPJPE | obj CD med / mean | F@5 / F@10 | contact F@5 obj |
|---|---|---|---|---|
| ground5 | 12.04 | 6.13 / 9.19 | 0.51 / 0.74 | 0.50 |
| cons4 | **11.29** | 5.84 / 9.50 | 0.52 / 0.74 | 0.51 |
| ghost | 11.54 | **5.70** / 9.32 | 0.52 / **0.75** | 0.51 |
| HORT | 9.14 | 7.54 / **8.59** | 0.40 / 0.68 | 0.42 |

On the full set the ghost ties cons4: better on 49% of frames, median per-frame CD difference +0.04 mm. The partial
run's tail gain (mean CD −0.41, F@10 +3 points on 310 frames) did not hold. The ghost is not worth its extra stage.

### Touch / hover vs depth error: two different predictions

- Touch vs hover is a property of the scene (is the hand touching?). The head's σ detects it (AUROC 0.77; DexYCB 0.91):
  contact pins the depth (one placement where the surfaces meet without passing through each other), so the head is
  sharp; hovering leaves the gap open, so σ widens.
- Depth error is a property of our estimate (is ρ̂ wrong?). Seed spread detects it: run the head on K independently
  sampled stage 1 pairs; if they disagree the image does not pin the geometry and any single answer is unreliable.
- They are complementary: σ is a weak error detector, seed spread a weak touch detector.

DexYCB, head on each of 4 seeds (stage 1 only, `--first-k 4 --rho-only`; 400 of 495 frames, shards hit the 3 h limit):

| signal | Spearman with ρ error | AUROC, error > 4% |
|---|---|---|
| head σ | 0.23 | 0.69 |
| seed spread (std of log ρ over 4 seeds) | **0.34** | **0.80** |
| σ + spread (rank sum) | 0.34 | 0.78 |

Coverage by seed spread, ours vs HORT on the same frames (object CD mm, F@5):

| kept | CD median | CD mean | F@5 |
|---|---|---|---|
| 100% | **7.24** vs 7.72 | 10.77 vs **8.79** | **0.46** vs 0.39 |
| 80% | **6.62** vs 7.45 | 8.32 vs 8.23 | **0.49** vs 0.40 |
| 60% | **5.93** vs 7.44 | **7.66** vs 8.01 | **0.51** vs 0.41 |
| 50% | **5.65** vs 7.40 | **7.38** vs 7.88 | **0.52** vs 0.42 |

Object contact stays ahead (~0.47 vs 0.42); hand MPJPE level. σ alone on OakInk: HORT keeps the object lead at every
coverage (σ–error Spearman 0.34 there); seed spread on OakInk not yet run.

### Depth averaging (`--rho-avg`: geometric mean of the head over 4 seeds)

From the seed run: median ρ error 1.32% (one seed) → 1.18% (mean of 4), mean 1.83 → 1.72. Full evals with `--rho-avg`
were cut off when the RunPod balance ran out (Dec 26); saved frames, ρ only (no MANO fits yet):

| set | frames | single median / mean / > 4% | averaged median / mean / > 4% | averaged better |
|---|---|---|---|---|
| DexYCB | 376 | 1.38 / 1.92 / 9% | **1.26 / 1.80 / 8%** | 55% |
| OakInk | 199 | 1.62 / 2.27 / 17% | 1.66 / **2.19 / 13%** | 53% |

Saved: `avg_dex_0..5` (397 frames with meshes), `m3avg_oakink_0..2` (199). Not run: HO3D / HOI4D / ARCTIC. K = 16 test
(`k16_dex_*`, 150 random frames, nested seeds 1/2/4/8/16; analysis `scripts/bench/analysis/kcov.py`) ~50 frames saved: too few.
To finish: rerun the missing shards (the launcher skips existing jobs), MANO fits, score.

## Is the head's wrong depth a penetrating placement? (Dec 31, CPU, `scripts/bench/analysis/pen/`)

Saved stage 2 meshes of the 6000-step control (`ev_ix_ctrl2`, lcd_v1; 151 frames), and the GT MANO + YCB meshes of
all 495 frames. The object is swept along its camera ray (scaled about the camera centre, +-8% in 0.25% steps) with
the hand fixed. Penetration: a hand surface point is inside if 12 of its 16 nearest object surface samples' outward
normals put it inside (generated meshes are open on one face, so ray parity and voxel fill fail); depth = distance to
the surface; "max" = the deepest 0.2% of hand points (`sd_sweep.py`). Validated on GT at the true placement: median
0.58 mm, never > 1 mm (exact signed distance: 0.46 mm), as the benchmark's `original_pen1_gap2` audit requires.
(A first version used a voxel fill that treats the bowl's cavity as solid; its numbers were wrong and are replaced.)

273 of the 495 frames are the YCB bowl. Its walls are thin, so a finger pushed through comes out the other side and
the inside test cannot see it; bowl frames are reported apart. Non-bowl (solid objects):

GT shapes (222 frames), median max penetration (mm) vs object depth offset:

| offset % | -6 | -4 | -2 | -1 | 0 | +1 | +2 | +4 | +6 |
|---|---|---|---|---|---|---|---|---|---|
| GT shapes | 4.9 | 5.8 | 4.4 | 1.9 | **0.0** | 0.9 | 2.4 | 1.7 | 0.0 |

With perfect shapes the least-penetrating depth within +-4% is the true depth to within 1% on 95% of frames:
for solid objects, non-penetration pins the depth well.

Generated shapes (62 non-bowl frames), max penetration > 2 mm, by the head's rho error:

| rho error | n | at the head's depth | at the true depth | median at head / truth (mm) |
|---|---|---|---|---|
| 0-1% | 23 | 9% | 13% | 0.0 / 0.0 |
| 1-2% | 15 | 20% | 27% | 0.0 / 0.0 |
| 2-4% | 21 | 38% | 62% | 1.3 / 6.3 |
| > 4% | 3 | 0% | 33% | 0.0 / 0.0 |

- The head's wrong guesses are mostly not penetrating, and less so than the truth would be with these shapes. In the
  2-4% bin the true depth would put the generated hand 6.3 mm (median) into the generated object: the generated shapes
  collide at the truth, and the head settles where they do not. The error comes from the shapes, not from ignoring
  penetration.
- Least penetration within +-2% of the head's depth, non-bowl: median 1.29 -> 1.12%, mean -0.21 points
  [-0.36, -0.09], better on 37% / worse on 24% of frames. Within +-1%: -0.15 [-0.25, -0.06]. Within +-4% the gain
  disappears (-0.03 [-0.26, +0.22]): far from the head, the least-penetrating spot is often a wrong pose.
- Bowl frames (89): head 1.26%; penetration is not measurable this way, and snapping is neutral or worse.

So penetration is a strong depth cue with accurate shapes and a small one with ours: a local penetration snap gives
about -0.2 points on solid objects. Better contact-region shapes would make it worth more; penetrating the bowl needs
a crossing test (hand and object surfaces intersecting), not an inside test.

## Does a DexYCB-only generator transfer? (Dec 31, `scripts/bench/analysis/xfer/`)

The DexYCB-only generator (`pair_s0_rhojit4` + `s0_hand_512` / `s0_obj_512`) was run on 150 random held-out frames per
dataset (seed 0, keys in the folder; `s3://xray-hands/work/m3/eval_transfer_v1`). The M3 multi-dataset generator was
compared on the same frames (`m3hb2_*` rows). Both use the same ρ head (`rho_m3_v2b`) and learned depth, so only the
generator differs. M3 trained on other HO3D / HOI4D / ARCTIC sequences. Neither model saw OakInk, its objects or its
grasps. Medians; the differences are paired with 2000-sample bootstrap 95% CIs.

| dataset | obj CD (DexYCB-only / M3) | hand CD | obj IoU | hand IoU | contact mm | ρ err % | M3 better on obj CD |
|---|---|---|---|---|---|---|---|
| HO3D (YCB objects) | 8.32 / 7.46, +1.5 [+0.1, +2.8] | 3.75 / 3.15 | 0.152 / 0.158 | 0.303 / 0.357 | 6.3 / 5.8 | 2.55 / 2.48 | 54% |
| HOI4D | 15.9 / 6.2, +15.2 [+11.6, +19.1] | 5.52 / 2.25 | 0.075 / 0.222 | 0.162 / 0.410 | 7.9 / 4.9 | 3.42 / 1.51 | 82% |
| ARCTIC | 20.5 / 8.5, +15.5 [+11.4, +19.8] | 6.61 / 3.66 | 0.096 / 0.221 | 0.171 / 0.320 | 12.5 / 6.1 | 1.25 / 0.76 | 85% |
| OakInk (unseen by both) | 12.3 / 8.2, +3.6 [+1.5, +5.6] | 3.74 / 3.28 | 0.094 / 0.134 | 0.275 / 0.325 | 7.1 / 5.7 | 2.70 / 1.62 | 65% |

- The DexYCB-only model does not generalise. It is near M3 only on HO3D, whose objects are the same YCB set.
- On HOI4D and ARCTIC it is 2–2.5× worse. M3 saw other sequences of these datasets, so this is partly in-distribution
  for M3.
- OakInk is the clean test, since neither model saw it. Training on more datasets still lowers object CD by about a
  third and ρ error by 40%. The diversity of the data transfers to new objects, not only to the datasets trained on.
- ρ moves with the generator even with the head fixed: a worse generated shape gives a worse depth.
- Cost: 4 H100 NVL pods, about $12.
