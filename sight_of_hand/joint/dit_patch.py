"""Hand -> object exchange inside Pixal3D's stage 1 DiT (spec, "Hand to object"), at runtime (no Pixal3D fork).

Each stage 1 token's C_HAND hand features (sight_of_hand.joint.exchange.hand_token_features) are appended to the proj
tensor ([B, 16^3, 1024 + C_HAND]). Every ProjectAttention block gets a zero-initialized, bias-free `hand_lora_A`
(Linear(C_HAND, 1536) weight) next to proj_linear: out = cross_attn(global) + proj_linear(proj) + hand(proj_hand).
Zero init: a fresh model is exactly the object-only model, and an all-zero feature block adds nothing, so dropping the
whole proj tensor for classifier-free guidance drops the hand with the image (spec, "Losses"). The name contains
'lora_A' so the LoRA tooling (freeze, save, load, EMA) carries it. Add it after LoRA injection and after loading an
object-only LoRA (whose state has no hand keys), before loading a joint checkpoint.
The amodal branch's mask channels (sight_of_hand.b0.amodal_cond on c1-amodal-branch) used the same mechanism.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sight_of_hand.joint.exchange import C_HAND


def add_hand_linears(model, c=C_HAND):
    from pixal3d.modules.attention.proj_attention import ProjectAttention
    n = 0
    for mod in model.modules():
        if isinstance(mod, ProjectAttention) and not hasattr(mod, "hand_lora_A"):
            ch = mod.proj_linear.out_features
            dev = next(mod.parameters()).device
            mod.hand_lora_A = nn.Parameter(torch.zeros(ch, c, device=dev, dtype=torch.float32))
            n += 1
    return n


_DBG = {"done": False}


def install():
    from pixal3d.modules.attention import proj_attention as pa
    if getattr(pa.ProjectAttention, "_joint_hand", False):
        return

    def forward(self, x, context):
        g, p = (context["global"], context["proj"]) if isinstance(context, dict) else context
        lin = self.proj_linear
        cin = lin.in_features
        out = self.cross_attn_block(x, g)
        if not _DBG["done"] and hasattr(self, "hand_lora_A"):
            _DBG["done"] = True
            print(f"[dit_patch] proj {tuple(p.shape)} dtype {p.dtype}, proj_linear in {cin}, hand used {p.shape[-1] > cin}",
                  flush=True)
        if p.shape[-1] > cin:
            if hasattr(self, "hand_lora_A"):
                # explicit cast to the autocast dtype (as the LoRA factors): F.linear under autocast would reuse a
                # cached cast of this leaf, and a cast cached during the no-grad pass 1 has no graph (no gradient)
                from sight_of_hand.b0.lora import _autocast_dtype
                dt = _autocast_dtype(p)
                out = out + F.linear(p[..., cin:cin + C_HAND].to(dt), self.hand_lora_A.to(dt)).to(out.dtype)
            p = p[..., :cin]
        return out + lin(p)

    pa.ProjectAttention.forward = forward
    pa.ProjectAttention._joint_hand = True


def with_hand(cond, hand_feat):
    """cond {'global', 'proj'} (dense) + (B, T, C_HAND) -> a new cond with the features appended to proj."""
    p = cond["proj"]
    return {"global": cond["global"], "proj": torch.cat([p, hand_feat.to(p.dtype)], -1)}


def drop(cond, mask):
    """Zero the whole condition (image and hand) where mask (B,) is True: Pixal3D's negative condition is zeros."""
    out = {}
    for k, v in cond.items():
        m = mask.view(-1, *[1] * (v.ndim - 1)).to(v.device)
        out[k] = torch.where(m, torch.zeros_like(v), v)
    return out
