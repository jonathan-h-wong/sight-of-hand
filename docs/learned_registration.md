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
