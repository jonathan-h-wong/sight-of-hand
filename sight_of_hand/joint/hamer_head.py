"""HaMeR as the hand branch (spec, "Hand branch"): frozen ViT-H backbone, its MANO transformer-decoder head turned into
a flow head that predicts the clean MANO state x0_hat.

  backbone   HaMeR's ViT-H/16 on the 256 x 192 centre of the 256 x 256 hand crop -> 192 tokens x 1280, run once per
             sample and cached (load_hamer / backbone_tokens).
  head       HaMeR's decoder: ONE query token cross-attending to the 192 image tokens, 6 layers, dim 1024; readouts
             (6D pose x 16, beta, weak-perspective camera) are residuals on the MANO mean parameters, exactly as HaMeR.
  flow       xt_in: an MLP of [x_t (normalized state, 109), sinusoidal t (256)] whose last layer is zero-initialized,
             added to the query token embedding. ctx_in: a zero-initialized Linear(C_OBJ, 1280) added to the image
             tokens, i.e. to the cross-attention keys and values (object -> hand exchange). At initialization both are 0,
             so x0_hat is HaMeR's prediction at every t (spec, "At initialization").
  output     HaMeR's (rotations, beta, camera) -> the joint-flow state (sight_of_hand.joint.hand): the weak-perspective
             camera is replaced by the known crop camera (depth tz = 2 f / (256 s) with the crop focal f = 256 / L_n)
             and the hand is moved along its centre ray to the oracle distance r_h (v1 uses true depth, as C1).
"""
import math

import torch
import torch.nn as nn

from sight_of_hand.joint import exchange as X
from sight_of_hand.joint import hand as H
from sight_of_hand.joint.hamer_vendor.pose_transformer import TransformerDecoder

IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)
FOCAL_HAMER, IMG_HAMER = 5000.0, 256.0


class ManoHead(nn.Module):
    """HaMeR's MANOTransformerDecoderHead (transformer_decoder, 6D joints, zero input token, 1 IEF iteration)."""

    def __init__(self, mean_params):
        super().__init__()
        self.transformer = TransformerDecoder(num_tokens=1, token_dim=1, dim=1024, depth=6, heads=8, mlp_dim=1024,
                                              dim_head=64, dropout=0.0, emb_dropout=0.0, norm="layer",
                                              context_dim=1280)
        self.decpose = nn.Linear(1024, 96)
        self.decshape = nn.Linear(1024, 10)
        self.deccam = nn.Linear(1024, 3)
        self.register_buffer("init_hand_pose", torch.as_tensor(mean_params["pose"], dtype=torch.float32)[None])
        self.register_buffer("init_betas", torch.as_tensor(mean_params["shape"], dtype=torch.float32)[None])
        self.register_buffer("init_cam", torch.as_tensor(mean_params["cam"], dtype=torch.float32)[None])


def timestep_embedding(t, dim=256, max_period=10000):
    half = dim // 2
    f = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * 1000 * f[None]
    return torch.cat([torch.cos(a), torch.sin(a)], -1)


class HandFlowHead(nn.Module):
    def __init__(self, mean_params, normalizer):
        super().__init__()
        self.head = ManoHead(mean_params)
        self.norm = normalizer
        self.xt_in = nn.Sequential(nn.Linear(H.STATE_DIM + 256, 1024), nn.SiLU(), nn.Linear(1024, 1024))
        nn.init.zeros_(self.xt_in[2].weight)
        nn.init.zeros_(self.xt_in[2].bias)
        self.ctx_in = nn.Linear(X.C_OBJ, 1280)
        nn.init.zeros_(self.ctx_in.weight)
        nn.init.zeros_(self.ctx_in.bias)

    def raw(self, tokens, x_t=None, t=None, obj_feat=None):
        """tokens (B,192,1280); x_t (B,109) normalized; t (B,) in [0,1]; obj_feat (B,192,C_OBJ) -> HaMeR outputs
        rotmats (B,16,3,3), betas (B,10), cam (B,3)."""
        B = tokens.shape[0]
        hd = self.head
        tr = hd.transformer
        x = tr.to_token_embedding(torch.zeros(B, 1, 1, device=tokens.device, dtype=tokens.dtype))
        x = tr.dropout(x) + tr.pos_embedding[:, :1]
        if x_t is not None:
            x = x + self.xt_in(torch.cat([x_t, timestep_embedding(t)], -1).to(x.dtype))[:, None]
        ctx = tokens
        if obj_feat is not None:
            ctx = ctx + self.ctx_in(obj_feat.to(ctx.dtype))
        x = tr.transformer(x, context=ctx)[:, 0]
        pose = hd.decpose(x) + hd.init_hand_pose
        betas = hd.decshape(x) + hd.init_betas
        cam = hd.deccam(x) + hd.init_cam
        R = H.rot6d_to_rotmat(pose.reshape(B, 16, 6))
        return R, betas, cam

    def x0(self, tokens, x_t, t, obj_feat, mano, L_n, r_h):
        """Normalized x0_hat (B,109) and the unnormalized state."""
        R, betas, cam = self.raw(tokens, x_t, t, obj_feat)
        s = hamer_to_state(R, betas, cam, mano, L_n, r_h)
        return self.norm.norm(s), s


def hamer_to_state(R, betas, cam, mano, L_n, r_h):
    """HaMeR's outputs in the 256 x 256 hand crop -> unnormalized state. The crop focal is f = 256 / L_n pixels; HaMeR's
    depth tz = 2 F / (256 s) at F = 5000 becomes tz = 2 f / (256 s) = 2 / (L_n s); then the whole hand is shifted
    along the ray through its bounding-box centre so that centre sits at the oracle distance r_h."""
    B = R.shape[0]
    v, j = mano.forward_rotmat(R, betas)
    tz = 2.0 / (L_n.view(B) * cam[:, 0].clamp(min=1e-3))
    tvec = torch.stack([cam[:, 1], cam[:, 2], tz], -1)
    v = v + tvec[:, None]
    wrist = j[:, 0] + tvec
    c = (v.min(1).values + v.max(1).values) / 2
    k = r_h.view(B, 1) / c.norm(dim=-1, keepdim=True).clamp(min=1e-4)
    wrist = wrist + (k - 1) * c
    return H.params_to_state(R, betas, wrist, r_h)


def load_hamer(ckpt, mean_params_npz, backbone=True):
    """-> (ViT backbone or None, ManoHead) with HaMeR's released weights."""
    import numpy as np
    from sight_of_hand.joint.hamer_vendor.vit import vit
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    mp = dict(np.load(mean_params_npz))
    head = ManoHead(mp)
    hs = {k[len("mano_head."):]: v for k, v in sd.items() if k.startswith("mano_head.")}
    missing, unexpected = head.load_state_dict(hs, strict=False)
    missing = [m for m in missing if not m.startswith("init_")]
    if missing or unexpected:
        raise RuntimeError(f"HaMeR head weights: missing {missing[:5]} unexpected {unexpected[:5]}")
    bb = None
    if backbone:
        bb = vit(None)
        bs = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        bb.load_state_dict(bs, strict=True)
        bb.eval()
    return bb, head


def preprocess(crops_uint8):
    """(B,256,256,3) uint8 RGB crops -> the ViT input (B,3,256,192) (normalized, centre 192 columns)."""
    x = crops_uint8.permute(0, 3, 1, 2).float() / 255.0
    m = torch.tensor(IMG_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMG_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - m) / s)[:, :, :, 32:-32]


@torch.no_grad()
def backbone_tokens(bb, crops_uint8):
    """-> (B,192,1280) image tokens (B, 1280, 16, 12 -> token-first, row-major as HaMeR's head)."""
    f = bb(preprocess(crops_uint8).to(next(bb.parameters()).dtype))
    return f.flatten(2).transpose(1, 2)
