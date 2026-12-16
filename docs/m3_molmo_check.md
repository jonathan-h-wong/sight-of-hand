# Molmo3-8B zero-shot on the M3 check frames

The same 904 frames as the frozen-head check (`scripts/m3/prep_head_check.py`: HO3D 215, HOI4D 112, ARCTIC 300,
E2 = ARCTIC s05 head-mounted 277; none seen by any model). `scripts/m3/molmo_check.py` on an A40 (`jobs/molmo_check.sh`),
scored by `scripts/m3/analyze_molmo_check.py`. Full report and scored tables:
`s3://xray-hands/work/b0/jobs/m3_molmo_check/out/{report.md,scored/}`. Cost ~$0.8.

![INSID3 vs Molmo3 "left/right hand" (green = GT visible target hand)](figs/m3_molmo_side_hand.jpg)

## Visible masks (IoU vs GT visible mask; miss = IoU < 0.3)

| | HO3D | HOI4D | ARCTIC | E2 |
|---|---|---|---|---|
| hand, INSID3 k5 | 0.63 (11% miss) | 0.40 (37%) | 0.24 (63%) | 0.29 (49%) |
| hand, Molmo3 "Segment the hand." | 0.71 (0%) | 0.63 (12%) | 0.31 (48%) | 0.36 (35%) |
| hand, Molmo3 "Segment the left/right hand." | **0.72 (0.5%)** | **0.68 (7%)** | **0.58 (18%)** | **0.69 (7%)** |
| object, INSID3 k5 | 0.79 | 0.50 | 0.74 | 0.85 |
| object, "...that the hand is holding." | 0.77 | 0.57 | 0.77 | 0.87 |
| object, "...that the left/right hand is holding." | 0.76 | 0.58 | 0.72 | 0.82 |
| object, name ("Segment the waffle iron.") | 0.75 | 0.55 | 0.45 | 0.69 |
| object, held-by-side, else name, else INSID3 | **0.81 (2% miss)** | **0.67 (5%)** | **0.78 (6%)** | **0.86 (3%)** |

- Left/right works: answers on the wrong hand (< 20% of the mask on the target) drop from 30-44% (INSID3) to 4% (E2)
  and 13% (ARCTIC fixed cameras, where the person faces the camera and small, far hands are often missed: 9% empty).
- Molmo3 also stops the forearm spill: answers with < 60% of their pixels on the hand fall from 78-86% (INSID3) to
  10-23% on HOI4D / ARCTIC / E2.
- Hand IoU still falls with occlusion (E2 by bin: 0.75 / 0.75 / 0.73 / 0.45).

## Amodal understanding: none found zero-shot

- "Segment the entire left hand, including any part hidden behind the object." and the same for the object: Molmo3
  echoes the phrase in a `<seg>` tag but returns an **empty mask on 96-100% of frames** (object: 54-99%); the
  non-empty ones cover 0-3% of the hidden part.
- Points on GT joints (projected MANO joints; distance in units of the hand's full-box diagonal, hit = within 0.1):
  - Palm centre hidden: hit 4-10%; visible: 22-46%. A pointer limited to the *visible* hand would hit a hidden palm
    50-58% of the time, so Molmo3 is not pointing into the occluded hand.
  - Fingertips: the prompt mostly yields 0-2 points, not 5 (ARCTIC: no points on 94% of frames). Hidden tips: hit
    1-15% vs 27-54% for the visible-only pointer. Of the points on frames with >= 20% of the hand hidden, 0-8% land on
    the hidden part (HOI4D 40%, 37 frames); with perfect points the ceiling of this measure is ~55%.

## Padding the visible box vs the GT full (amodal) box

Cover = the padded box contains >= 95% of the full box. "True visible" is the best any padding rule can do.

| | pad 1.0 | 1.2 | 1.3 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| object, true visible mask (all sets) | 0.83-0.87 | 0.93-0.97 | 0.96-0.99 | 0.97-1.00 | 0.99-1.00 |
| object, Molmo3 fallback mask | 0.16-0.44 | 0.59-0.78 | 0.70-0.82 | 0.78-0.89 | 0.87-0.96 |
| hand, true visible mask: hidden 0-10% | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 |
| hand, true visible: hidden 10-30% | 0.34 | 0.68 | 0.73 | 0.87 | 0.98 |
| hand, true visible: hidden 30-60% | 0.19 | 0.39 | 0.47 | 0.59 | 0.77 |
| hand, true visible: hidden > 60% | 0.06 | 0.15 | 0.18 | 0.25 | 0.40 |

- **Object: padding is enough.** Hands hide little of the object's extent: 1.2-1.3x on the true visible box covers
  93-99% of frames (IoU with the full box ~0.65-0.70). With Molmo3 masks the shortfall is mask quality, not
  occlusion; 1.5x covers 78-89%.
- **Hand: padding is not enough** once a third or more is hidden (1.5x covers 59% / 25% in the 30-60% / >60% bins,
  at IoU ~0.46), which is most ARCTIC / E2 frames. The hand needs a learned amodal step.

## The frozen head ignores its prompts

The DexYCB-trained head (v2) gives the same boxes with INSID3 prompts, Molmo3 prompts and even the *true* visible
masks as prompts (hand box IoU 0.387 / 0.38 / 0.388 over all 904 frames): on these datasets it reads the image, not
the prompt. A retrained head must be made to follow the prompt (train with two-hand frames where the prompt marks one).

## Latency (batch 1, A40, Transformers, bf16, 8 crops; 40 frames)

| prompt | median | p90 |
|---|---|---|
| "Segment the left/right hand." | 1.08 s | 1.37 s |
| "Segment the object that the left/right hand is holding." | 1.26 s | 1.50 s |
| both in one prompt | 1.39 s | 1.65 s |

An A40 is roughly half an L40S; even at 2-3x faster on an H100 with vLLM this is ~2 Hz, i.e. keyframes, not per frame.
