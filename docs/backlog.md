# Backlog

Open ideas and unfinished runs, roughly in priority order. Costs are rough RunPod estimates. Results go in
`docs/learned_registration.md`.

## Finish (started, cut off by the RunPod balance on Dec 26)

- **Depth-averaging evals (`--rho-avg`, 4 seeds).** Saved: DexYCB 397/495 frames, OakInk 199/298 (meshes, no MANO
  fits). Not run: HO3D, HOI4D, ARCTIC. Re-run `scripts/bench/analysis/launch_avg.sh` (skips existing jobs), then
  `chain_avg.sh` (fits + scoring). DexYCB + OakInk only ~$10, all five sets ~$35.
- **K = 16 seed test** (`k16_dex_*`, 150 random DexYCB frames, nested 1/2/4/8/16 seeds, stage 1 only). ~50 frames
  saved; ~$4 to finish. Answers whether more seeds sharpen the depth average and the spread detector.

## Paper ablations still missing

- **Exchange off on OakInk.** The exchange helps the hand (MPJPE 9.40 -> 8.3-8.75 on DexYCB) but not the object.
  Measure exchange-off on OakInk to see how much of the generated hand's out-of-domain advantage over WiLoR
  (9.3 vs 14.1 mm) comes from the grasp context. One eval + fit, ~$10.
- **Check WiLoR's training data excludes OakInk.** The "generated hand beats a dedicated hand estimator out of
  domain" claim rests on OakInk. Paper / repo check, no cost.
- **Validation thresholds.** The 5% sensor gate and any seed-spread cutoff were looked at on test frames. Compute
  seed spreads on M3 validation frames, pick thresholds there, freeze, re-report. Stage 1 only, ~$10.

## New methods

- **Depth-free exchange: cross-attention to the other part's image features.** The current exchange passes 3D
  latent tokens whose placement depends on rho. 2D image features need no depth: the hand branch attends to the
  object crop's features (and vice versa), injected into the stage 1 layers, so the exchange no longer waits on
  registration. Note the hand crop (pad 1.5) already holds some object pixels. Needs a stage 1 fine-tune.
  **Tried Dec 30** (sight_of_hand/pair/img_xattn.py, `--img-xattn`): zero-init cross-attention every 4th DiT block
  from each cell to the partner's projected DINO features, keyed by the partner camera ray (no depth). Three arms
  fine-tuned 3000 steps from pair_s0 (rho-jitter recipe), DexYCB keys_sub150, learned depth, medians:

  | arm | obj CD mm | hand CD mm | obj IoU | contact err mm | rho err % |
  |---|---|---|---|---|---|
  | exchange on, no image features (control) | 6.04 | 2.70 | 0.127 | 4.24 | 1.36 |
  | image features + exchange | 5.42 | 2.64 | 0.144 | 4.18 | 1.20 |
  | image features, exchange off | 6.55 | 2.69 | 0.127 | 4.87 | 1.39 |

  Image features + exchange is best on every metric, mostly the object, but no paired 95% CI excludes 0 at n=150
  (obj CD -0.46 mm mean, CI -1.20..+0.23). Exchange off is worse (hand CD +0.22 mm, CI +0.05..+0.44): image
  features add to the exchange, not replace it. Next if pursued: longer training / the full 495 keys.
  **Dec 31, longer training:** control and image features + exchange each continued +3000 steps (6000 total),
  full lcd_v1 (495 keys), learned depth. Medians (ref = pair_s0rhojit), paired mean diff image - control [95% CI]:

  | metric | ref | control 6k | image 6k | image - control | frames better |
  |---|---|---|---|---|---|
  | obj CD mm | 5.86 | 5.62 | 5.84 | -0.01 [-0.42, +0.41] | 53% |
  | hand CD mm | 2.56 | 2.50 | 2.50 | +0.04 [-0.02, +0.11] | 48% |
  | obj IoU | 0.147 | 0.150 | 0.152 | +0.004 [-0.014, +0.024] | 53% |
  | hand IoU | 0.431 | 0.433 | 0.428 | -0.003 [-0.010, +0.003] | 47% |
  | contact err mm | 4.66 | 4.82 | 4.91 | +0.10 [-0.41, +0.64] | 54% |
  | rho err % | 1.32 | 1.34 | 1.26 | **-0.12 [-0.23, -0.02]** | 54% |

  The 150-key object gain does not hold on 495 keys. Only rho improves, slightly but significantly. The longer
  control is no different from ref on any metric: DexYCB stage 1 has plateaued, so more steps do not help here.
  Verdict: harmless, a small rho gain, not a headline. Only worth keeping if it is trained on M3 data anyway.
- **Learned failure detector.** Small model predicting P(rho error > 4%) from the head's sigma, the per-seed rho
  estimates and the head's per-seed features. Train on generated samples of M3 *train* frames (the head's sigma never
  saw generator errors: it was trained on encoded GT shapes). Data ~3,000 frames x 4 seeds, stage 1 only, ~$35-45;
  training a few dollars. Target: beat seed spread's AUROC 0.80.
- **Generated novel views as extra inputs (small orbit).** A camera-controlled novel-view model renders a few views
  on a small orbit around the hand-object look-at point (a few degrees of azimuth / elevation), fed as noisy extra
  views to generation (stock Pixal3D takes multiple views) and to registration: a pseudo depth sensor. The views
  add knowledge from a much larger prior (video models learn 3D from huge amounts of motion), so if that model's
  implicit relative depth beats ours (~1.3% rho) they improve accuracy directly; even if not, its errors differ from
  ours, so fusing helps and cross-model disagreement is another failure signal. Caveats: unlike a real sensor, its
  errors are tied to the input image's ambiguity (systematic, not independent noise), so averaging generated views
  does not cancel them; small angles give little parallax (a 1% rho error
  is ~8 mm, ~0.7 mm lateral shift at 5 deg) while fidelity drops past ~15-20 deg; hands are hard for these models.
  Value is most likely an independent second opinion (different prior, different errors). Cheap test on OakInk,
  which has real calibrated views: replace a real second view with a generated one at the same pose, compare rho
  and object CD. Candidates: Stable Virtual Camera (SEVA, open weights), LagerNVS (real time, small motion).
  **Tried Dec 30** (scripts/mv/nvs_views.py, nvs_recon.py) on DexYCB lcd_v1 frames, 8 views at +-5 / +-10 deg.
  Scoring needs a sub-pixel matcher: EfficientLoFTR snaps to its 8 px grid (reads ~0 for a 3.3 px shift); dense
  RAFT flow is used. Camera scale must be swept (the models' scene scale is unknown): best LagerNVS 4, SEVA 16.
  At the best scale the views beat no-motion reprojection (LagerNVS 7.5 vs 10 px) with the overall shift right, but
  reproduce only ~30% of the true hand-object parallax and ~0 of the per-pixel motion (R2 ~0.1). Stock Pixal3D MV
  with generated views, relative depth medians (LagerNVS 80 frames / SEVA 40 frames):

  | cond | LagerNVS fused | LagerNVS separate | SEVA fused | SEVA separate |
  |---|---|---|---|---|
  | mono | 3.10 | 5.36 | 2.97 | 5.82 |
  | + 4 generated (5 deg) | 3.01 | 3.78 | 3.36 | 9.24 |
  | + 8 generated | 3.21 | 4.44 | 3.72 | 5.42 |
  | 2 real views | 0.70 | 0.80 | 0.83 | 1.38 |

  Only LagerNVS + separate improves (5.36 -> 3.78%, paired CI -2.1..-0.2 pts; hand CD 21 -> 16 mm), reaching about
  fused-mono level; fused is unchanged; SEVA helps nowhere and worsens object CD. All far from the learned pipeline
  (~1.2-1.4%). Not pursued: the views are near re-renders of the input. LagerNVS is ~0.1 s/view, SEVA ~49 s/8 views.
- **Longer M3 training.** Resume from pre-decay checkpoints (stage 1 step 20000, stage 2 step 10000) to ~60k with a
  fresh decay; aimed at DexYCB / HO3D hands and objects. ~$250-300 + ~$40 evals.

## Other

- ARCTIC hand-object penetration (max depth > 5 mm on 37% of frames); hypothesis: articulated objects
  reconstructed closed.
- Multi-view (real calibrated views) depth row on OakInk.
- Organize the open PRs; mark dead ends (loop refinement, ghost, coarse/fine heads).
