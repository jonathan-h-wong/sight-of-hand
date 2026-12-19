# Paired stage 2 on DexYCB (1K-step pilot)

Branch `claude/pair-stage2`. Code: `sight_of_hand/pair/sparse.py`, `scripts/pair/train_pair_s2.py`,
`eval_pair.py --pair-512`, job `scripts/pair/jobs/eval_s2_dex.sh`.

## Model
- One stage 2 network (shape512) runs the hand and object of a frame in one batch.
- Per-token LoRA slots: each token uses the hand or object adapter, so per-part LoRAs load into it unchanged.
- Cross-part exchange after blocks 3, 7, ..., 27: each token reads the partner part's features at its own camera-space
  position. It reads at 3 pooled scales (1, 3, 5 cells) with an occupancy channel. Zero-init up-projection;
  gated off for CFG-dropped pairs and 10% of pairs (p-xoff).
- Unguided CFG pass at sampling runs with the exchange off.

## Run
- `pair512_dex`: DexYCB only, batch 16 pairs (16 samples per part per step, same as the per-part runs), lr 2e-4 adapters
  and 1e-3 for new parts, WSD. It started from fresh LoRAs, not the per-part ones.
- Speed about 410 steps/h on an H100, i.e. about 1.35x slower per sample than per-part. Stopped at 1K steps for budget.
- Held-out velocity MSE at step 1000, exchange on vs off: identical to 3 decimals at every t
  (e.g. hand t0.5 0.2584 / 0.2582). The exchange weights did move (up-projection norms about 6.5 each);
  only tokens within about 2 cells of the partner get any signal, so the token-mean loss cannot show it.

## E1 quick (130 frames, stage 1 = pair_s0 20K for every row; medians)

| stage 2 | chamfer hand | chamfer obj | F@5 hand | F@5 obj | contact F@5 hand | contact F@5 obj | contact err mm | pen mm |
|---|---|---|---|---|---|---|---|---|
| paired 1K | 2.613 | 2.240 | 0.879 | 0.927 | 0.799 | 0.972 | 3.145 | 0.982 |
| paired 1K, exchange off | 2.619 | 2.235 | 0.880 | 0.926 | 0.794 | 0.974 | 3.165 | 1.052 |
| per-part 1K | 2.560 | 2.275 | 0.882 | 0.919 | 0.801 | 0.981 | 3.126 | 0.973 |
| per-part 3K | 2.550 | 2.253 | 0.882 | 0.920 | 0.805 | 0.969 | 3.128 | 0.879 |

Per-frame chamfer win rates for paired 1K:
- Against exchange off: hand 44%, obj 50%.
- Against per-part 1K: hand 19%, obj 45%.
- Against per-part 3K: hand 22%, obj 42%.

## Reading
- **The per-part baseline is not step-matched; it is far ahead.** The job logs show the following:
  - hbox15_512 and c1box_512 are fine-tunes (3K steps, batch 16) of the C1 stage 2 LoRAs. Those C1 LoRAs were trained
    8K steps (batch 16) first, so "per-part 1K" has 9K steps behind it.
  - The paired model started from zero LoRA at step 0. Paired 1K is therefore within 0.05 mm of LoRAs with 9x the
    training.
  - For stage 1, pair_s0 ran 20K steps at 8 pairs from scratch (adapter LR 1e-3). That equals the two per-part
    retrains combined (hbox15_ss64 and c1box_ss64: 10K each at batch 8), which also started from C1 LoRAs.
- **The exchange does nothing measurable at 1K.** On vs off differ by <=0.02 mm chamfer and coin-flip win rates.
  Penetration is 0.98 vs 1.05 mm and contact error 3.15 vs 3.17 mm, both within noise on 130 frames.
- **Paired is slightly worse on the hand than per-part.** The median gap is about +0.05 mm chamfer and it is consistent
  (per-part wins 81% of frames). The object is level.
  - The gap is not from the exchange, since turning it off does not close it.
  - Likely causes:
    - The shared part embedding on the timestep modulation, trained at lr 1e-3.
    - Pair-only sampling (24.6K pairs vs 27.8K hand instances).
    - The WSD schedule vs the per-part run's schedule.
- **This pilot does not follow the stage 1 pair recipe**, so it shows "no gain early", not "no gain".
  - pair_s0 (stage 1) ran 20K steps at 8 pairs, matching the hand + object LoRA steps combined (2 x 10K).
  - That recipe here would be 6K steps (2 x 3K) with a decayed schedule. This run stopped at 1K steps
    (16 pairs/step), undecayed, about 1/6 of the iterations.
  - In stage 1, most of the pair gain came late: hand chamfer was 3.22 at 10K and 2.55 at 20K.
  - The EMA (0.999) at step 1000 still holds about 37% of the zero init, which damps the zero-init exchange further.

## If continued
- Cheapest fair test: init the slots from hbox15_512 / c1box_512 (they load unchanged) and train 2-3K steps, so
  the only difference from per-part is the joint training and exchange.
- Full stage 1 matched recipe: 8 pairs per step, 6K steps, warmup then decay to 0, same LRs; eval at 6K.
- Warm-start the slots from the per-part 3K LoRAs, freeze or drop the part embedding, and train only the exchange.
  This isolates whether cross-part reads help at all.
- Add a loss weighted toward tokens near the partner (contact band), so the exchange gets a gradient signal
  that is not diluted by the far tokens.
- Profile the 1.35x per-sample slowdown (dense grid scatter + pooling per exchange block) before any M3-scale run.

## Warm-start test (pair512_dexw)

Slots initialised from the finished per-part LoRAs (hbox15_512, c1box_512 final EMA), then 2K steps at 16 pairs
(constant LR for 1K, linear decay to 0 over the last 1K), same LRs as above. Eval as above (130 frames, stage 1 = pair_s0 20K).
Held-out velocity MSE: hand improves slightly (t0.8 0.106 -> 0.100), object flat, exchange on = off throughout.

| stage 2 | chamfer hand | chamfer obj | F@5 hand | F@5 obj | contact F@5 hand | contact F@5 obj | contact err mm | pen mm |
|---|---|---|---|---|---|---|---|---|
| paired warm 2K | 2.550 | 2.283 | 0.882 | 0.923 | 0.803 | 0.978 | 3.134 | 0.907 |
| paired warm 2K, exchange off | 2.550 | 2.280 | 0.883 | 0.922 | 0.804 | 0.978 | 3.132 | 0.981 |
| per-part 3K | 2.550 | 2.253 | 0.882 | 0.920 | 0.805 | 0.969 | 3.128 | 0.879 |

Per-frame chamfer win rates for paired warm 2K:
- Against exchange off: hand 47%, obj 51%.
- Against per-part: hand 45%, obj 55%.

Penetration, exchange on minus off, per frame (bootstrap 95% CI of the mean):
- Warm 2K: -0.003 mm [-0.11, 0.10].
- Scratch 1K: -0.045 mm [-0.15, 0.08].

**Verdict: a tie.** Joint training with the exchange neither helps nor hurts any metric. The exchange is not used:
same-weight on/off rows are identical within noise. Per the agreed rule (proceed to the full from-scratch M3 recipe only
if paired beats per-part on chamfer/F), the M3 paired stage 2 run is not started.

Why stage 2 may not benefit where stage 1 did:
- Stage 2 refines shape inside cells that stage 1 already placed in a shared camera frame. The relative placement and
  contact layout, which the exchange can inform, are fixed by then.
- Each part's image conditioning (projected pixel features) already shows the other part where they touch.
- The contact band is a small share of tokens and of the loss. A contact-weighted loss is the one untested lever left.
