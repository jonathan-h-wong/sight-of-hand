# Frozen WiLoR as the hand localizer (M3 check frames)

WiLoR (official repo, `detector.pt` + `wilor_final.ckpt`, demo pipeline: YOLO hand detector with handedness ->
MANO regressor on each detection, rescale 2.0, projected with WiLoR's own focal length) on the same frames as the
INSID3 / Molmo3 checks: the 904-frame check set and the 972-frame held-out set (val splits + E2), with
`scripts/m3/wilor_check.py` (RTX 4090) and `scripts/m3/analyze_wilor_check.py`. Outputs:
`s3://xray-hands/work/b0/jobs/m3_wilor_check/out/`. Cost ~$1 (plus two failed installs).

**Deployed rule:** the detector's hands of the requested side, confidence >= 0.3, highest confidence. **Box:** the
projected MANO mesh's box (full hand by construction). Detector class 1 = right.

![WiLoR mesh (orange) vs GT full hand (green) and GT visible hand (yellow), 30-60% hidden](figs/m3_wilor_occluded.jpg)

## Held-out set (972 frames; check set in brackets)

| | HO3D* | HOI4D | ARCTIC | E2 |
|---|---|---|---|---|
| target hand found (mesh box IoU >= 0.3) | 1.00 [1.00] | 0.95 [0.94] | 0.79 [0.85] | 0.92 [0.92] |
| handedness of the chosen hand correct | 1.00 | 1.00 | 1.00 | 1.00 |
| found, by hidden bin 0-10 / 10-30 / 30-60 / >60% | 1 / 1 / 1 / 1 | 0.95 / - / - / - | 0.96 / 0.88 / 0.85 / 0.39 | 0.97 / 1.00 / 0.99 / 0.66 |
| mesh box IoU with GT full box (when found) | 0.85 | 0.83 | 0.82 | 0.83 |
| mesh box x1.2 covers the full box (when found) | 0.99 | 0.89 | 0.87 | 0.81 |
| end to end mesh box IoU (misses = 0), 30-60% hidden | 0.86 | - | 0.67 | 0.80 |

\* HO3D is in WiLoR's training data (as for HaMeR); its numbers are optimistic. I have not checked whether ARCTIC or
HOI4D are.

Same frames, other routes to the full-hand box (check set, ARCTIC / E2): frozen v2 head 0.15 / 0.29 IoU; Molmo3
left/right mask, padded x1.2: 0.50 / 0.56 IoU (33% / 29% cover); even the *true* visible mask padded x1.2: 0.62 / 0.63
IoU (50% / 56% cover). WiLoR's mesh box: 0.80 / 0.84 IoU when found.

## Does it see hidden fingers? Yes.

Projected WiLoR keypoints vs GT joints (distance / GT full-box diagonal, hit = within 0.1); "visible-only" = the nearest
visible hand pixel, the best a method confined to the visible hand could do:

| hidden joint | ARCTIC | E2 | HO3D* |
|---|---|---|---|
| fingertip: WiLoR / visible-only | 0.61 / 0.36 | 0.71 / 0.34 | 0.96 / 0.34 |
| palm centre: WiLoR / visible-only | 0.85 / 0.54 | 0.88 / 0.54 | 1.00 / 0.70 |

(held-out set). Molmo3 zero-shot: hidden fingertips 1-15%, hidden palm 4-10%. The mesh silhouette covers 39-67% of
the hidden hand area (check set; a per-triangle raster, so the silhouette IoUs are a lower bound).

## Where it fails

- Hands more than 60% hidden: found on 39% (ARCTIC fixed cameras) and 66% (E2) of frames.
- ARCTIC fixed cameras with small, far subjects: 79% found overall.

## Speed

RTX 4090, fp32, batch 1: detector 6 ms, MANO regressor 50 ms median for ~2 hands (20-140 ms) -> ~15-20 Hz per frame
without the demo's fp16 / compile options. Molmo3: ~1.1 s per prompt on an A40.

## Consequence for the pipeline

Frozen WiLoR for the hand (box = projected mesh box, ~x1.1-1.2), frozen Molmo3 "object the <side> hand is holding"
(name / INSID3 fallback) padded ~x1.3-1.5 for the object, then the lifting model. No amodal head training needed.
Open: the >60%-hidden regime (Molmo3's left/right mask padded is a fallback when WiLoR finds nothing), and Molmo3's
latency for the object (keyframes + tracking).
