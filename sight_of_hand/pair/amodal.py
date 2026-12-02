"""Per-token amodal channels for the exchange gate (spec, "Exchange gating": amodal perception).

Each token's cell centre (camera frame, from its crop geometry) is projected into the frame with K, and three
box-filtered mask maps are read there (bilinear), as fractions in [0, 1]:

    0  object hidden behind the hand:  obj_amodal & ~obj_modal & hand_modal
    1  hand hidden behind the object:  hand_amodal & ~hand_modal & obj_modal
    2  amodal overlap (contact proxy): hand_amodal & obj_amodal

The box filter (default 9 px, about one token's footprint at DexYCB distances) turns the masks into coverage maps.
Masks: any source with the four keys of sight_of_hand.amodal.store (GT amodal_v1, or a predicted head's output).
"""
import numpy as np

from sight_of_hand.b0 import crop as C

RES = 16


def cell_centres_np(res=RES):
    ax = (np.arange(res) + 0.5) / res - 0.5
    return np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)


def channel_maps(masks, box=9):
    from scipy.ndimage import uniform_filter
    ha, oa = masks["hand_amodal"].astype(bool), masks["obj_amodal"].astype(bool)
    hm, om = masks["hand_modal"].astype(bool), masks["obj_modal"].astype(bool)
    maps = [oa & ~om & hm, ha & ~hm & om, ha & oa]
    return np.stack([uniform_filter(m.astype(np.float32), box, mode="constant") for m in maps])


def token_channels(maps, K, geo, res=RES):
    """maps (3,H,W) float, K (3,3), crop geometry dict -> (res^3, 3) float32."""
    from scipy.ndimage import map_coordinates
    p = C.grid_to_cam(cell_centres_np(res), geo)
    z = np.maximum(p[:, 2], 1e-6)
    uv = (p @ np.asarray(K, np.float64).T)[:, :2] / z[:, None]
    out = np.stack([map_coordinates(m, [uv[:, 1], uv[:, 0]], order=1, mode="constant", cval=0.0) for m in maps], -1)
    out[p[:, 2] <= 0] = 0
    return np.clip(out, 0, 1).astype(np.float32)


def corrupt(masks, rng, max_px=4):
    """Stand-in for predicted-mask quality: random per-mask dilation or erosion by up to max_px."""
    from scipy.ndimage import binary_dilation, binary_erosion
    out = {}
    for k, m in masks.items():
        n = int(rng.integers(-max_px, max_px + 1))
        m = m.astype(bool)
        if n > 0:
            m = binary_dilation(m, iterations=n)
        elif n < 0:
            m = binary_erosion(m, iterations=-n)
        out[k] = m
    return out
