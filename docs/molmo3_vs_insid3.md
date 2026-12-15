# Molmo3 vs INSID3: zero-shot prompt masks (DexYCB s0 val)

Question: are Molmo3's zero-shot masks better prompts for the amodal head than INSID3's? Both models are asked for
the visible (modal) mask of the hand and of the grasped object. Nothing is trained.

## Setup

- **Frames:** the INSID3 box-test queries (`scripts/insid3/prep_box_test.py`, `s3://xray-hands/work/insid3/box_test_v1/data.tar`):
  727 DexYCB s0 val frames from 40 sequences, all 20 grasped YCB categories, 280 approach and 447 contact frames.
- **INSID3:** the saved masks from `insid3_box_v1` (DINOv3 ViT-L, 1024 px). k5 (5 reference shots) is the deployed
  setting; k1 is a single shot.
- **Molmo3:** `allenai/Molmo3-8B` (m8) and `-4B` (m4), Transformers 5.26, bf16, 8 crops (m8c24 uses 24 crops),
  greedy decoding. Prompt modes:
  - `text`: "Segment the hand." / "Segment the \<YCB name\>."
  - `held`: "Segment the object that the hand is holding." Object only; no class name.
  - `img1`: an image prompt. Molmo3 treats a reference image plus points as cross-view *correspondence* and
    answers with points, never a mask (I tried several phrasings). So this mode runs in two steps: (1) take the
    INSID3 reference with 3 points inside its GT mask and point to the matching spot on the query; (2) on the query
    alone, "Segment the object at these points."
  - `imgtext1`: `img1`, with the class name in step 2.
- **Scoring** (`scripts/molmo3/compare.py`): the same for every method. First keep the components at least 20% the
  size of the largest (the rule the prompted head's prompts use). Then:
  - **IoU:** against the GT visible mask.
  - **miss:** IoU < 0.3.
  - **Occlusion:** the hidden share of the part's amodal mask. For the object this counts anything that hides it, not
    only the hand.
  - **CIs:** 95%, from a bootstrap that resamples whole sequences.

## Results

![IoU and miss rate by occlusion](figs/molmo3_vs_insid3_occlusion.png)

**Examples.** Random frames, 3 per occlusion bin (`scripts/molmo3/gallery.py`). Left: INSID3 k5. Right: Molmo3-8B text.
Predicted hand masks are orange and object masks blue. GT visible outlines are green (hand) and yellow (object).
![gallery](figs/molmo3_vs_insid3_gallery.jpg)

The largest disagreements, 3 each way, against the INSID3 fallback combination:
- [hand](figs/molmo3_vs_insid3_disagree_hand.jpg)
- [object](figs/molmo3_vs_insid3_disagree_obj.jpg)

**Hand.** Molmo3 text is clearly better below 60% occlusion and ties INSID3 above it.

| method | IoU | miss | 0-10 | 10-30 | 30-60 | >60 | miss 0-10 | miss 10-30 | miss 30-60 | miss >60 |
|---|---|---|---|---|---|---|---|---|---|---|
| n | 727 | | 523 | 80 | 80 | 44 | | | | |
| INSID3 k5 | 0.526 | 22.8% | 0.552 | 0.604 | 0.443 | 0.219 | 18.0% | 11.3% | 38.8% | 72.7% |
| Molmo3-8B text | **0.652** | **7.7%** | 0.699 | 0.685 | 0.566 | 0.197 | 2.9% | 1.3% | 11.3% | 70.5% |
| Molmo3-4B text | 0.648 | 6.9% | 0.692 | 0.677 | 0.550 | 0.238 | 2.9% | 1.3% | 7.5% | 63.6% |
| 8B text, INSID3 where empty | 0.660 | 6.3% | 0.702 | 0.685 | 0.566 | 0.282 | 2.1% | 1.3% | 11.3% | 56.8% |

8B text minus INSID3 k5:
- IoU: +0.127 [+0.109, +0.146].
- Misses: −15.1 points [−18.6, −11.7].
- By bin, IoU is significantly higher in every bin up to 60%. In the >60% bin the difference is −0.022 [−0.136, +0.082].

**Grasped object.** Molmo3 text is better on IoU, but its miss rate is not lower. The two models fail on different
frames, so combining them is the strongest option.

| method | IoU | miss | empty | 0-10 | 10-30 | 30-60 | >60 | miss 0-10 | miss 10-30 | miss 30-60 | miss >60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n | 727 | | | 355 | 163 | 137 | 71 | | | | |
| INSID3 k5 | 0.613 | 15.1% | 3.0% | 0.724 | 0.634 | 0.515 | 0.191 | 5.4% | 6.1% | 23.4% | 69.0% |
| Molmo3-8B text | 0.670 | 16.9% | 12.9% | 0.822 | 0.684 | 0.480 | 0.244 | 4.8% | 9.8% | 30.7% | 67.6% |
| Molmo3-4B text | 0.638 | 20.8% | 16.9% | 0.797 | 0.634 | 0.463 | 0.187 | 7.6% | 15.3% | 33.6% | 74.6% |
| Molmo3-8B held | 0.527 | 31.6% | 19.4% | 0.485 | 0.686 | 0.580 | 0.266 | 42.0% | 9.2% | 16.8% | 60.6% |
| 8B text, INSID3 where empty | **0.712** | **10.9%** | 3.0% | 0.835 | 0.723 | 0.591 | 0.304 | 3.1% | 4.3% | 14.6% | 57.7% |

Differences against INSID3 k5:

| method | IoU | misses (points) |
|---|---|---|
| 8B text | +0.057 [+0.000, +0.116] | +1.8 [−5.3, +8.7] |
| 8B text, INSID3 where empty | +0.099 [+0.054, +0.149] | −4.3 [−10.1, +0.9] |

The fallback combination is better in every occlusion bin. In the >60% bin it adds +0.113 IoU [+0.020, +0.255].

- **Most text-prompt misses on the object are empty answers (12.9%), not wrong masks.** They cluster in categories
  whose name doesn't describe the object well. Per-category IoU, 8B text vs INSID3 k5:

  | category | 8B text | INSID3 k5 |
  |---|---|---|
  | 052 clamp | 0.31 | 0.56 |
  | 021 bleach cleanser | 0.47 | 0.71 |
  | 019 pitcher | 0.68 | 0.82 |

  The opposite happens elsewhere: mustard bottle 0.79 vs 0.29, tomato soup can 0.85 vs 0.58. Better names (or a
  short description per object) are a free knob I did not tune.
- **`held` depends on the grasp phase.** On contact frames it is the best object prompt: IoU 0.689 vs 0.579, misses
  10.7% vs 18.8%. Before contact it mostly returns nothing (46% empty), which is the right answer to the question
  it was asked. It needs no category name, so it is worth considering for unknown objects at deployment.
- **Image prompts do not work zero-shot:** `img1` is 99.9% misses and `imgtext1` 94–98%.
  - Step 1 (correspondence) finds a point on the query in only 14% of hand prompts and 29% of object prompts. For
    the hand it usually answers "not visible", because the reference shows a different person.
  - Step 2 (segment at a point) often answers with a point instead of a mask.
  - On CPU, an oracle point inside the GT mask still gave IoU ≤ 0.55.
  - Molmo3 was not trained for point-prompted or reference-image segmentation, so its prompting is text only.
- **Not sensitive to crops or model size:** 24 crops change nothing (±0.003). The 4B model is as good as the 8B on the
  hand and worse on the object (more empty answers).
- **Speed:** about 0.18 s per prompt for 8B on an L40S, batched 8. INSID3 at 1024 px took about 0.5 s per query
  (`insid3_box_v1`).

## What this means for the amodal head

- As a zero-shot prompt source, Molmo3 text is a clear upgrade for the hand. For the object, it is an upgrade when
  INSID3 fills in where Molmo3 returns nothing.
- Neither model helps much above 60% occlusion: about 57–70% of those frames are misses. That regime still depends on
  the learned amodal head, as expected.
- These are prompt-mask results only. Whether Molmo3 makes a better *backbone* is a separate experiment: its SigLIP2
  features, or its LLM hidden states at the `<seg>` token, would feed the head. Run it if this result justifies it.

## Reproduce

```bash
BOOT=scripts/runpod/light_gpu_bootstrap.sh \
  bash scripts/runpod/b0_submit.sh molmo3_box_v1 scripts/molmo3/jobs/molmo3_box_test.sh "NVIDIA L40S" 14400 200
python scripts/molmo3/compare.py --data data/ --insid3 insid3_run/s1024 --molmo m8=molmo3_8b \
  --molmo m8c24=molmo3_8b_c24 --molmo m4=molmo3_4b --fallback m8_text_or_ins5=m8_text,insid3_k5 \
  --plot insid3_k5,insid3_k1,m8_text,m4_text,m8_held,m8_text_or_ins5 --out compare/
```

- **Outputs:** `s3://xray-hands/work/b0/jobs/molmo3_box_v1/out/`, with the masks and rows for each run, plus
  `compare_final/`: `summary.md` (every table, including k1, the image modes and per-category IoU), `scored.parquet`
  and the example sheets.
- **Pinned revisions:** Molmo3-8B `db451fd`, Molmo3-4B `820a65d`.
