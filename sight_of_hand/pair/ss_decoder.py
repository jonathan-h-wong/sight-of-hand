"""Pixal3D / TRELLIS sparse-structure decoder (ss_dec_conv3d_16l8: 8 x 16^3 latent -> 64^3 occupancy logits), a
standalone port so the learned-registration head can decode part latents without the Pixal3D package. Weights:
TencentARC/Pixal3D ckpts/ss_dec_conv3d_16l8_fp16.safetensors. Also: occupied cells -> surface points + normals."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HF_URL = "https://huggingface.co/TencentARC/Pixal3D/resolve/main/ckpts/ss_dec_conv3d_16l8_fp16.safetensors"


class _LN(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)


class _Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = _LN(c), _LN(c)
        self.conv1, self.conv2 = nn.Conv3d(c, c, 3, padding=1), nn.Conv3d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class _Up(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.conv = nn.Conv3d(ci, co * 8, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        B, C, H, W, D = x.shape
        x = x.view(B, C // 8, 2, 2, 2, H, W, D).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(B, C // 8, H * 2, W * 2, D * 2)


class _Down(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.conv = nn.Conv3d(ci, co, 2, stride=2)

    def forward(self, x):
        return self.conv(x)


class SSDecoder(nn.Module):
    def __init__(self, ch=(512, 128, 32)):
        super().__init__()
        self.input_layer = nn.Conv3d(8, ch[0], 3, padding=1)
        self.middle_block = nn.Sequential(_Res(ch[0]), _Res(ch[0]))
        bl = []
        for i, c in enumerate(ch):
            bl += [_Res(c), _Res(c)]
            if i < len(ch) - 1:
                bl.append(_Up(c, ch[i + 1]))
        self.blocks = nn.ModuleList(bl)
        self.out_layer = nn.Sequential(_LN(ch[-1]), nn.SiLU(), nn.Conv3d(ch[-1], 1, 3, padding=1))

    def forward(self, z):
        h = self.middle_block(self.input_layer(z))
        for b in self.blocks:
            h = b(h)
        return self.out_layer(h)[:, 0]

    @classmethod
    def load(cls, path):
        from safetensors.torch import load_file
        m = cls()
        if not Path(path).exists():
            import urllib.request
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(HF_URL, path)
        m.load_state_dict({k: v.float() for k, v in load_file(str(path)).items()})
        return m.eval().requires_grad_(False)



ENC_URL = "https://huggingface.co/microsoft/TRELLIS-image-large/resolve/main/ckpts/ss_enc_conv3d_16l8_fp16.safetensors"


class SSEncoder(nn.Module):
    """The matching encoder (ss_enc_conv3d_16l8: 64^3 occupancy -> 8 x 16^3 latent, posterior mean), so an edited
    occupancy (e.g. a voxel majority vote over samples) can be turned back into a stage 1 latent."""

    def __init__(self, ch=(32, 128, 512)):
        super().__init__()
        self.input_layer = nn.Conv3d(1, ch[0], 3, padding=1)
        bl = []
        for i, c in enumerate(ch):
            bl += [_Res(c), _Res(c)]
            if i < len(ch) - 1:
                bl.append(_Down(c, ch[i + 1]))
        self.blocks = nn.ModuleList(bl)
        self.middle_block = nn.Sequential(_Res(ch[-1]), _Res(ch[-1]))
        self.out_layer = nn.Sequential(_LN(ch[-1]), nn.SiLU(), nn.Conv3d(ch[-1], 16, 3, padding=1))

    def forward(self, occ):
        h = self.input_layer(occ[:, None].float() if occ.dim() == 4 else occ.float())
        for b in self.blocks:
            h = b(h)
        return self.out_layer(self.middle_block(h))[:, :8]  # mean half of (mean, logvar)

    @classmethod
    def load(cls, path):
        from safetensors.torch import load_file
        m = cls()
        if not Path(path).exists():
            import urllib.request
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(ENC_URL, path)
        m.load_state_dict({k: v.float() for k, v in load_file(str(path)).items()})
        return m.eval().requires_grad_(False)


@torch.no_grad()
def surface_points(logits, n_pts, generator=None):
    """logits (B, 64, 64, 64) -> occupied cells subsampled to n_pts per sample: idx (B, n, 3) uint8, outward normals
    from the logit gradient (B, n, 3) int8 (x127), valid (B, n) bool."""
    B, R = logits.shape[0], logits.shape[-1]
    lp = F.pad(logits.float()[:, None], (1, 1, 1, 1, 1, 1), mode="replicate")[:, 0]
    g = torch.stack([lp[:, 2:, 1:-1, 1:-1] - lp[:, :-2, 1:-1, 1:-1], lp[:, 1:-1, 2:, 1:-1] - lp[:, 1:-1, :-2, 1:-1],
                     lp[:, 1:-1, 1:-1, 2:] - lp[:, 1:-1, 1:-1, :-2]], -1)  # (B, R, R, R, 3), points inward
    idx = torch.zeros(B, n_pts, 3, dtype=torch.uint8, device=logits.device)
    nrm = torch.zeros(B, n_pts, 3, dtype=torch.int8, device=logits.device)
    val = torch.zeros(B, n_pts, dtype=torch.bool, device=logits.device)
    occ = logits > 0
    for b in range(B):
        ijk = occ[b].nonzero()
        if len(ijk) == 0:
            continue
        if len(ijk) > n_pts:
            ijk = ijk[torch.randperm(len(ijk), device=ijk.device, generator=generator)[:n_pts]]
        n = len(ijk)
        v = -g[b][ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
        idx[b, :n], nrm[b, :n], val[b, :n] = ijk.to(torch.uint8), (v * 127).round().to(torch.int8), True
    return idx, nrm, val
