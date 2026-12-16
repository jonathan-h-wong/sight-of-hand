# INSID3 prompts

INSID3 (training-free in-context segmentation on frozen DINOv3 ViT-L/16) gives the hand and grasped-object masks
that prompt the amodal head. Box test: `box_test.py`; training prompts: `insid3_train_masks.py`; amodal boxes from
its prompts: `amodal_from_insid3.py`.

## Per-frame cost (`profile_insid3.py`, `jobs/profile_insid3.sh`)

RTX 4090, AMD EPYC 7443 host, 5 shots, 100 DexYCB box-test queries, hand + object per frame, median ms:

| size | path | encode | cluster (dist + fit) | aggregate | other | total |
|---|---|---|---|---|---|---|
| 512 | stock (`box_test.py`) | 111 | 24 | 28 | 7 | **172** |
| 512 | fast | 26 | 12 | 1 | 1 | **40** |
| 1024 | stock | 607 | 446 | 32 | 13 | **1106** |
| 1024 | fast | 55 | 213 | 1 | 8 | **285** |

One ViT-L forward on a 512 crop (the prompted head's backbone): 21 ms.

- **stock** re-encodes the k references with the target on every call, clusters the target's patches once per class
  (sklearn average linkage on the CPU, over an N x N distance matrix, N = 1024 at 512 px, 4096 at 1024 px), and
  computes cluster statistics in Python loops. The library's own `segment()` gives the same masks (IoU 1.000).
- **fast** caches each class's reference features, encodes the target once, clusters once per frame (the clustering
  depends only on the target), and replaces the loops with scatter sums.
- At 1024 the CPU clustering is 73 % of the fast path. At 512 the fast path is ~25 fps for INSID3, ~16 fps with the
  head, on one GPU, serially.

### Instability at 1024

On the CPU (fp32) fast and stock give identical masks. On the GPU (bf16 autocast) the target encoded alone vs in a
batch with its references differs by rounding noise only, yet at 1024 px 21 % of hand masks and 12 % of object masks
change by more than 0.1 mask IoU (min 0.02); at 512 px, 3-4 %. Mean box IoU against the GT modal box is unchanged
(hand 0.540 vs 0.538, object 0.543 vs 0.549 at 1024): the changes go both ways. The thresholded agglomerative
clustering turns tiny feature differences into different cluster merges, so frame-to-frame output can flip even
when the image barely changes.
