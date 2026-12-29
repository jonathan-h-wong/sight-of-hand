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
- **Longer M3 training.** Resume from pre-decay checkpoints (stage 1 step 20000, stage 2 step 10000) to ~60k with a
  fresh decay; aimed at DexYCB / HO3D hands and objects. ~$250-300 + ~$40 evals.

## Other

- ARCTIC hand-object penetration (max depth > 5 mm on 37% of frames); hypothesis: articulated objects
  reconstructed closed.
- Multi-view (real calibrated views) depth row on OakInk.
- Organize the open PRs; mark dead ends (loop refinement, ghost, coarse/fine heads).
