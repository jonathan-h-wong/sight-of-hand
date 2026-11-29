"""Amodal mask branch in the Pixal3D DiTs (Sight of Hand doc, "Conditioning and the amodal mask branch").

The frozen amodal mask model's soft maps (amodal hand, amodal object, modal hand, modal object; C_mask = 4), already
warped into the C1 crop's pixels, are sampled through the SAME ProjGrid at the same camera as the DINO features, giving
a per-token proj_mask. Every ProjectAttention block gets a new zero-initialized, bias-free
mask_linear = Linear(C_mask, channels), and its output becomes cross_attn(global) + proj_linear(proj) +
mask_linear(proj_mask). With zero init and no bias, a fresh model equals the C1 model exactly, and a zero mask adds
nothing, so classifier-free guidance needs no sentinel: the trainer's dropout and the pipeline's negative condition
replace the whole proj tensor (masks included) by zeros, i.e. the mask is dropped together with the image.

Wiring, all at runtime (no Pixal3D fork):
  - the masks ride on the proj tensor: the image encoder's projected features gain C_mask channels
    ([B, R^3, 1024 + C_mask]); a block whose proj_context is wider than its proj_linear splits them off. The model
    forwards that hard-code a (global, proj) tuple are untouched.
  - the encoder gets the mask from a module-level slot: set_mask(m) / clear_mask() around inference calls; in training
    the dataset returns 'mask_cond' and the patched trainer get_cond puts it in the slot for that batch.
  - the per-block linear is named `mask_lora_A` so the LoRA tooling (requires_grad selection, lora_state_dict,
    load_lora, EMA) treats it as an adapter parameter: it trains, saves and loads with the LoRA. Add it AFTER
    lora.inject (so it is not wrapped itself) and BEFORE lora.load_lora.
  - training augmentation of the cached masks (spec "Train and test match"): dilation / erosion, noise, region
    dropout, and an occasional ground-truth mask (view00_mask_gt.png).
"""
import os
import random

import numpy as np

C_MASK = 4
_SLOT = {"m": None}
_AUG = {"on": False, "gt_prob": 0.1}


def set_mask(m):
    _SLOT["m"] = m


def clear_mask():
    _SLOT["m"] = None


def add_mask_linears(model, c_mask=C_MASK):
    """One zero-initialized, bias-free mask linear per ProjectAttention block (after lora.inject)."""
    import torch
    import torch.nn as nn
    from pixal3d.modules.attention.proj_attention import ProjectAttention
    n = 0
    for mod in model.modules():
        if isinstance(mod, ProjectAttention) and not hasattr(mod, "mask_lora_A"):
            ch = mod.proj_linear.out_features
            dev = next(mod.parameters()).device
            # fp32 like the LoRA factors, cast at use; [out, in] = a bias-free Linear(c_mask, ch) weight, zero init
            mod.mask_lora_A = nn.Parameter(torch.zeros(ch, c_mask, device=dev, dtype=torch.float32))
            n += 1
    return n


def _augment(m, torch, F):
    """m [C, H, W] float in [0, 1] (train only)."""
    r = random.random
    if r() < 0.3:  # dilation or erosion of the soft map (max-pool of m or of 1 - m)
        k = random.choice((3, 5, 7))
        if r() < 0.5:
            m = F.max_pool2d(m[None], k, 1, k // 2)[0]
        else:
            m = 1 - F.max_pool2d((1 - m)[None], k, 1, k // 2)[0]
    if r() < 0.3:
        m = (m + torch.randn_like(m) * 0.05).clamp(0, 1)
    if r() < 0.2:  # region dropout
        H, W = m.shape[-2:]
        h, w = int(H * random.uniform(0.1, 0.4)), int(W * random.uniform(0.1, 0.4))
        y, x = random.randint(0, H - h), random.randint(0, W - w)
        m = m.clone()
        m[:, y:y + h, x:x + w] = 0
    return m


def load_mask_png(path, torch):
    from PIL import Image
    return torch.from_numpy(np.asarray(Image.open(path), np.float32) / 255.0).permute(2, 0, 1).contiguous()


def install(train_aug=False, gt_prob=0.1):
    import torch
    import torch.nn.functional as F
    from pixal3d.datasets import components
    from pixal3d.modules.attention import proj_attention as pa
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as icp
    if getattr(pa.ProjectAttention, "_b0_amodal", False):
        return
    _AUG.update(on=train_aug, gt_prob=gt_prob)

    # 1. blocks: split the mask channels off a wider proj context
    def pa_forward(self, x, context):
        g, p = (context["global"], context["proj"]) if isinstance(context, dict) else context
        lin = self.proj_linear
        cin = lin.in_features
        out = self.cross_attn_block(x, g)
        if p.shape[-1] > cin:
            if hasattr(self, "mask_lora_A"):
                dt = p.dtype
                out = out + F.linear(p[..., cin:], self.mask_lora_A.to(dt)).to(out.dtype)
            p = p[..., :cin]
        return out + lin(p)

    pa.ProjectAttention.forward = pa_forward
    pa.ProjectAttention._b0_amodal = True

    # 2. image encoder: append the ProjGrid-sampled mask to the projected DINO features
    enc_forward = icp.DinoV3ProjFeatureExtractor.forward

    def enc(self, image, camera_angle_x=None, distance=None, mesh_scale=None, transform_matrix=None):
        g, p = enc_forward(self, image, camera_angle_x, distance, mesh_scale, transform_matrix)
        m = _SLOT["m"]
        if m is not None:
            m = m.to(device=p.device, dtype=torch.float32)
            pm = self.proj_grid(m, camera_angle_x, distance, mesh_scale, transform_matrix, BHWC=False)
            p = torch.cat([p, pm.to(p.dtype)], -1)
        return g, p

    icp.DinoV3ProjFeatureExtractor.forward = enc

    # 3. trainer: the batch's mask_cond -> the slot for this get_cond
    Mixin = icp.ImageConditionedProjMixin
    for name in ("get_cond", "get_inference_cond"):
        orig = getattr(Mixin, name)

        def wrapped(self, cond, _orig=orig, **kwargs):
            m = kwargs.pop("mask_cond", None)
            _SLOT["m"] = m
            try:
                return _orig(self, cond, **kwargs)
            finally:
                _SLOT["m"] = None

        setattr(Mixin, name, wrapped)

    # 4. dataset: view00_mask.png (predicted, 4 channels) -> pack['mask_cond'], augmented in training
    get_inst = components.ViewImageConditionedMixin.get_instance

    def get_instance(self, root, instance):
        pack = get_inst(self, root, instance)
        d = os.path.join(root["render_cond"], instance)
        path = os.path.join(d, "view00_mask.png")
        gt = os.path.join(d, "view00_mask_gt.png")
        if _AUG["on"] and os.path.exists(gt) and random.random() < _AUG["gt_prob"]:
            path = gt
        m = load_mask_png(path, torch) if os.path.exists(path) else torch.zeros(C_MASK, 512, 512)
        if _AUG["on"]:
            m = _augment(m, torch, F)
        pack["mask_cond"] = m
        return pack

    components.ViewImageConditionedMixin.get_instance = get_instance
