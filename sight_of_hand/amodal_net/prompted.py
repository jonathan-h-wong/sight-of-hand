"""Prompted full-image amodal head (Sight of Hand doc, "Spec: prompted full-image amodal head").

    PromptedAmodalNet()(image [B,3,H,W] in [0,1], prompt [B,2,H,W] in [0,1]) -> logits [B,4,H/4,W/4]
    prompt channels: 0 hand, 1 object (INSID3 masks at deployment; corrupted GT visible masks in training)
    output channels: 0 amodal hand, 1 amodal object, 2 visible hand, 3 visible object

Frozen DINOv3 ViT-L/16 (the same checkpoint as Pixal3D and INSID3, through transformers) on the whole frame
(default 1024x768, H and W multiples of 16) -> patch tokens [B,1024,H/16,W/16]. No NAF upsampler (no NATTEN
dependency). Trainable head, about 3.9M parameters: 1x1 reduce to 256 + prompt embedding (average-pooled to the token
grid) + fixed 2D sine positions -> 4 global transformer blocks -> two x2 transposed-conv upsamplings with an RGB +
prompt skip at 1/4 resolution -> 4 logits.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DINO = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class FrozenDino(nn.Module):
    def __init__(self, dino=DINO, dtype=torch.bfloat16):
        super().__init__()
        from transformers import DINOv3ViTModel
        self.dino = DINOv3ViTModel.from_pretrained(dino, dtype=dtype).eval().requires_grad_(False)
        self.patch = self.dino.config.patch_size
        self.n_skip = 1 + getattr(self.dino.config, "num_register_tokens", 4)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode=True):  # always frozen
        return super().train(False)

    @torch.no_grad()
    def forward(self, image):
        B, _, H, W = image.shape
        x = ((image - self.mean) / self.std).to(self.dino.dtype)
        h = self.dino(pixel_values=x).last_hidden_state[:, self.n_skip:]
        return h.reshape(B, H // self.patch, W // self.patch, -1).permute(0, 3, 1, 2).float()


def sine_pos(d, h, w, device):
    """Fixed 2D sine/cosine positions [1, d, h, w] (d/4 frequencies per axis and function)."""
    q = d // 4
    f = torch.exp(-math.log(10000.0) * torch.arange(q, device=device) / q)
    y = torch.linspace(0, 1, h, device=device)[:, None] * f * 100
    x = torch.linspace(0, 1, w, device=device)[:, None] * f * 100
    py = torch.cat([y.sin(), y.cos()], 1)[:, None, :].expand(h, w, 2 * q)
    px = torch.cat([x.sin(), x.cos()], 1)[None, :, :].expand(h, w, 2 * q)
    return torch.cat([py, px], -1).permute(2, 0, 1)[None]


class Block(nn.Module):
    def __init__(self, d, heads, mlp=4):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.ln2(x))


def _up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 2, 2), nn.GroupNorm(16, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(16, cout), nn.GELU())


class PromptedHead(nn.Module):
    def __init__(self, in_ch=1024, d=256, depth=4, heads=8):
        super().__init__()
        self.d = d
        self.reduce = nn.Sequential(nn.Conv2d(in_ch, d, 1), nn.GroupNorm(32, d))
        self.pemb = nn.Sequential(nn.Conv2d(2, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, d, 1))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.ln = nn.LayerNorm(d)
        self.up1, self.up2 = _up(d, 128), _up(128, 64)
        self.skip = nn.Sequential(nn.Conv2d(5, 32, 3, padding=1), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(64 + 32, 64, 3, padding=1), nn.GroupNorm(16, 64), nn.GELU())
        self.out = nn.Conv2d(64, 4, 1)

    def forward(self, tok, image, prompt):
        B, _, h, w = tok.shape
        p_tok = F.adaptive_avg_pool2d(prompt, (h, w))
        x = self.reduce(tok) + self.pemb(p_tok) + sine_pos(self.d, h, w, tok.device)
        x = x.flatten(2).transpose(1, 2)
        for b in self.blocks:
            x = b(x)
        x = self.ln(x).transpose(1, 2).reshape(B, self.d, h, w)
        x = self.up2(self.up1(x))  # 1/4 of the input
        rs = lambda t: F.interpolate(t, size=x.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
        s = torch.cat([rs(image), rs(prompt)], 1)
        return self.out(self.fuse(torch.cat([x, self.skip(s)], 1)))


class PromptedAmodalNet(nn.Module):
    def __init__(self, dino=DINO, **head_kw):
        super().__init__()
        self.features = FrozenDino(dino)
        self.head = PromptedHead(**head_kw)

    def forward(self, image, prompt):
        return self.head(self.features(image), image, prompt)

    @torch.no_grad()
    def predict(self, image, prompt, size=None):
        """Sigmoid probabilities, optionally resized to `size` (H, W)."""
        p = torch.sigmoid(self(image, prompt).float())
        return F.interpolate(p, size=size, mode="bilinear", align_corners=False) if size else p
