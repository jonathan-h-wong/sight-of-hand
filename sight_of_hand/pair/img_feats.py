"""Stage 1's image features for the depth head: Pixal3D's DINOv3 ViT-L/16 at 512 px on a part's conditioning crop
(the same model, input and feature definition as its sparse-structure conditioning, so at inference the first pass's
features can be reused: stage 1 projects this 32 x 32 patch map into its voxel grid). Optionally a NAF-upsampled
copy (as Pixal3D's shape stage; needs natten). Frozen; kept out of the head's module tree.
feats(img) -> (lr (B, 1024, 32, 32), hr (B, 1024, T, T) or None)."""
import torch
import torch.nn.functional as F

MODEL = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class StageOneFeats:
    def __init__(self, naf_size=0, device="cuda"):
        self.naf_size, self.device, self.model, self.naf = naf_size, device, None, None

    def load(self):
        from transformers import DINOv3ViTModel
        self.model = DINOv3ViTModel.from_pretrained(MODEL).eval().requires_grad_(False).to(self.device)
        if self.naf_size:
            self.naf = torch.hub.load("valeoai/NAF", "naf", pretrained=True, device=self.device, trust_repo=True)
            self.naf.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, img):
        """img (B, 3, 512, 512) float in [0, 1] (RGB x the part matte, as the stage 1 conditioning)."""
        if self.model is None:
            self.load()
        m = torch.tensor(MEAN, device=img.device).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=img.device).view(1, 3, 1, 1)
        x = ((img - m) / s).to(self.model.embeddings.patch_embeddings.weight.dtype)
        h = self.model.embeddings(x, bool_masked_pos=None)
        pe = self.model.rope_embeddings(x)
        for layer in self.model.layer:
            h = layer(h, position_embeddings=pe)
        h = F.layer_norm(h, h.shape[-1:])
        nreg = getattr(self.model.config, "num_register_tokens", 4)
        B, g = img.shape[0], img.shape[-1] // self.model.config.patch_size
        lr = h[:, 1 + nreg:].reshape(B, g, g, -1).permute(0, 3, 1, 2).contiguous()
        hr = self.naf(img, lr, (self.naf_size, self.naf_size)) if self.naf is not None else None
        return lr, hr
