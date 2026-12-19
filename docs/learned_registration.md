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
