# M3 against competitors: DexYCB lcd_v1 and the M3 held-out sets

The M3 final model has the best object chamfer and object F@5 on all four sets, by 1.5-4.4x in median chamfer. It loses hand pose to HORT on DexYCB and HO3D and wins it on HOI4D and ARCTIC.

Model: the M3 final per-part stage 1/2 LoRAs (chunk 3, see `docs/m3_training_plan.md`). Scorer: `sight-of-hand-eval` branch `claude/m3-heldout-bench`, `scripts/bench/score.py` (wrist-aligned MPJPE/PA-MPJPE in mm, chamfer in mm and F@5 on 10K samples, contact F@5, penetration max in mm).

## Inputs each method gets (not equal)

| Method | Boxes | Mask | Depth |
|---|---|---|---|
| Ours | DexYCB: INSID3 + amodal head; held-out: GT + jitter | GT visible (modal) matte | GT crop depth r for hand and object |
| HORT | GT | own | own (WiLoR hand camera) |
| HOISDF (DexYCB only) | — | — | GT root |
| MCC-HO | GT | own | WiLoR hand; "GT hand" row uses the GT MANO hand |

The GT depth is the largest advantage ours gets; see "Test-time depth resolution" in the research overview for the plan to remove it.

## Medians on the frames every row has

Our row is missing frames that have no object crop record: DexYCB 1, HO3D 9, HOI4D 3, ARCTIC 5. Every row is scored on our frames only. MCC-HO (WiLoR hand) has HORT's hand, so its hand columns repeat HORT's.

### DexYCB lcd_v1 (494 frames)

|                     |   hand/mpjpe |   hand/pa_mpjpe |   hand/cd |   hand/f@5 |   obj/cd |   obj/f@5 |   contact_hand/f@5 |   contact_obj/f@5 | pen/max_mm   |
|:--------------------|-------------:|----------------:|----------:|-----------:|---------:|----------:|-------------------:|------------------:|:-------------|
| Ours (M3)           |         8.3  |            5.31 |      3.01 |       0.86 |     3.58 |      0.76 |               0.65 |              0.86 | 0.5          |
| HOISDF              |         8.1  |            4.41 |      3.33 |       0.81 |     9.5  |      0.29 |               0.62 |              0.24 | 0.76         |
| HORT                |         7.92 |            4.09 |      3.25 |       0.82 |     7.54 |      0.36 |               0.62 |              0.36 | —            |
| MCC-HO (WiLoR hand) |         7.92 |            4.09 |      3.25 |       0.82 |    19.67 |      0.17 |               0.61 |              0.11 | —            |
| MCC-HO (GT hand)    |         0    |            0    |      1.01 |       1    |    18.82 |      0.18 |               1    |              0.09 | —            |

### HO3D (31 frames)

|                     |   hand/mpjpe |   hand/pa_mpjpe |   hand/cd |   hand/f@5 |   obj/cd |   obj/f@5 |   contact_hand/f@5 |   contact_obj/f@5 | pen/max_mm   |
|:--------------------|-------------:|----------------:|----------:|-----------:|---------:|----------:|-------------------:|------------------:|:-------------|
| Ours (M3)           |         8.56 |            5.15 |      3.43 |       0.8  |     4.77 |      0.68 |               0.58 |              0.64 | 0.24         |
| HORT                |         3.42 |            2.17 |      1.89 |       0.98 |     7.26 |      0.41 |               0.97 |              0.58 | —            |
| MCC-HO (WiLoR hand) |         3.42 |            2.17 |      1.89 |       0.98 |    16.43 |      0.26 |               0.97 |              0.19 | —            |
| MCC-HO (GT hand)    |         0    |            0    |      1.02 |       1    |    15.26 |      0.26 |               1    |              0.15 | —            |

### HOI4D (37 frames)

|                     |   hand/mpjpe |   hand/pa_mpjpe |   hand/cd |   hand/f@5 |   obj/cd |   obj/f@5 |   contact_hand/f@5 |   contact_obj/f@5 | pen/max_mm   |
|:--------------------|-------------:|----------------:|----------:|-----------:|---------:|----------:|-------------------:|------------------:|:-------------|
| Ours (M3)           |         6.96 |            5.52 |      2.69 |       0.89 |     4.03 |      0.72 |               0.59 |              0.64 | 0.01         |
| HORT                |        21.04 |            8.3  |      7.12 |       0.46 |    13.42 |      0.21 |               0.28 |              0    | —            |
| MCC-HO (WiLoR hand) |        21.04 |            8.3  |      7.12 |       0.46 |    17.36 |      0.18 |               0.28 |              0.06 | —            |
| MCC-HO (GT hand)    |         0    |            0    |      0.9  |       1    |    11.46 |      0.34 |               1    |              0.07 | —            |

### ARCTIC (35 frames)

|                     |   hand/mpjpe |   hand/pa_mpjpe |   hand/cd |   hand/f@5 |   obj/cd |   obj/f@5 |   contact_hand/f@5 |   contact_obj/f@5 | pen/max_mm   |
|:--------------------|-------------:|----------------:|----------:|-----------:|---------:|----------:|-------------------:|------------------:|:-------------|
| Ours (M3)           |        10.06 |            6.73 |      3.42 |       0.83 |     4.2  |      0.7  |               0.6  |              0.62 | 1.8          |
| HORT                |        12    |            5.24 |      4.88 |       0.6  |    18.61 |      0.16 |               0.35 |              0.13 | —            |
| MCC-HO (WiLoR hand) |        12    |            5.24 |      4.88 |       0.6  |    30.56 |      0.14 |               0.35 |              0.08 | —            |
| MCC-HO (GT hand)    |         0    |            0    |      1.04 |       1    |    33.93 |      0.12 |               1    |              0.06 | —            |

## Means (ours vs HORT)

Our means sit well above our medians on hand pose: a few frames fail badly (HO3D worst, 18.6 mm mean vs 8.6 mm median).

**DexYCB lcd_v1**

|           |   hand/mpjpe |   hand/cd |   obj/cd | pen/max_mm   |
|:----------|-------------:|----------:|---------:|:-------------|
| Ours (M3) |        12.71 |      4.02 |     5.62 | 3.07         |
| HORT      |         9.1  |      3.61 |     8.59 | —            |

**HO3D**

|           |   hand/mpjpe |   hand/cd |   obj/cd | pen/max_mm   |
|:----------|-------------:|----------:|---------:|:-------------|
| Ours (M3) |        18.6  |      7.08 |     9.58 | 0.44         |
| HORT      |         3.56 |      1.96 |    10.31 | —            |

**HOI4D**

|           |   hand/mpjpe |   hand/cd |   obj/cd | pen/max_mm   |
|:----------|-------------:|----------:|---------:|:-------------|
| Ours (M3) |         9.13 |      3.12 |     5.1  | 0.17         |
| HORT      |        24.81 |      7.95 |    19.03 | —            |

**ARCTIC**

|           |   hand/mpjpe |   hand/cd |   obj/cd | pen/max_mm   |
|:----------|-------------:|----------:|---------:|:-------------|
| Ours (M3) |        11.28 |      3.97 |     5.24 | 6.54         |
| HORT      |        12.1  |      5    |    26.64 | —            |

## Caveats

- **HO3D hands are contaminated for the competitors.** Our HO3D held-out keys come from HO3D train sequences, and WiLoR (HORT and MCC-HO's hand) trained on HO3D. Their 3.4 mm MPJPE there is not a held-out number.
- **MCC-HO trained on HOI4D.** Its HOI4D numbers may include seen sequences.
- **MCC-HO objects are consistently poor** (object chamfer 16-34 mm on every set, DexYCB included). The GT-hand row is no better, so the hand input isn't the cause. This matches the earlier DexYCB lcd run, so it is not an artifact of the held-out export.
- **ARCTIC penetration.** Our ARCTIC mean penetration is dominated by a few frames (median 1.8 mm, mean 6.5 mm). Our earlier unmirrored eval had a similar median, so the left-hand mirroring is not the cause.
- **Small held-out sets.** 31-37 frames each; the per-set differences under about 1 mm are noise.
- **Ground truth as prediction.** Scoring GT as a prediction on 8 ARCTIC frames gives hand chamfer 1.04 and object chamfer 2.57 mm: that is the sampling floor for large objects.

## Against the DexYCB-only models

On DexYCB lcd_v1 (means), M3 trails the DexYCB-only paired models: object chamfer 5.62 vs 5.14 (pair_v1) and 4.90 (pair_s0); MPJPE 12.71 vs 11.52; hand chamfer 4.02 vs 3.60. The mixture costs DexYCB about 0.5 mm on objects and 1 mm on joints, and buys generalisation: same-recipe numbers on HOI4D and ARCTIC are within about 1 mm of DexYCB.
