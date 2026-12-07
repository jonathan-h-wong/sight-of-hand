"""Hand branch state for the joint flow (spec, "Hand branch"): MANO in HaMeR's parametrization, in the hand crop frame.

State x (STATE_DIM = 109), always a RIGHT hand (left hands are mirrored, spec "Handedness"):
  [0:6)     global orientation, 6D (HaMeR's rot6d: the first two columns of the rotation matrix)
  [6:96)    15 finger joint rotations, 6D each (absolute, as HaMeR's hand_pose rotmats; flat_hand_mean)
  [96:106)  shape beta (10)
  [106:109) wrist position in the hand crop frame divided by the crop distance r_h (so z ~ 1)
Mesh in the hand crop frame (metres): v = MANO(R, beta) - J0(R, beta) + t * r_h, the crop frame being the virtual
camera q = R_h p, x mirrored (q_x -> -q_x) for a left hand. hand_to_camera() undoes both.

Normalization: x_n = (x - mean) / std per dimension (stats from GT train states), so the unit-variance flow noise
matches the data (spec, "State").

fit_mano_params() recovers the GT state from DexYCB's hand vertices: DexYCB's hand is manopth MANO with 45 PCA
components (a full basis), so the RIGHT model with free (rotation, 45 PCA, beta, translation) represents any right-hand
mesh exactly and a mirrored left-hand mesh up to MANO's left/right asymmetry; the residual is reported per sample.
"""
import numpy as np
import torch
import torch.nn.functional as F

from sight_of_hand.b0.mano_fit import TIPS, Mano, _rodrigues

STATE_DIM = 109
SL_GO, SL_POSE, SL_BETA, SL_T = slice(0, 6), slice(6, 96), slice(96, 106), slice(106, 109)


def rot6d_to_rotmat(x):
    """HaMeR's convention: (..., 6) -> (..., 3, 3), columns b1, b2, b3 from a1 = x[:3], a2 = x[3:6]."""
    sh = x.shape[:-1]
    x = x.reshape(-1, 2, 3).permute(0, 2, 1)
    a1, a2 = x[:, :, 0], x[:, :, 1]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1).reshape(*sh, 3, 3)


def rotmat_to_rot6d(R):
    """(..., 3, 3) -> (..., 6): the first two columns, column-major (inverse of rot6d_to_rotmat on rotations)."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


class ManoR(Mano):
    """MANO driven by 16 absolute joint rotation matrices (HaMeR / smplx with pose2rot=False)."""

    def forward_rotmat(self, R, betas):
        """R (B,16,3,3), betas (B,10) -> verts (B,778,3), joints (B,21,3) with no translation (metres)."""
        B = R.shape[0]
        v = self.v_template + torch.einsum("vcs,bs->bvc", self.shapedirs, betas)
        J = torch.einsum("jv,bvc->bjc", self.J_regressor, v)
        eye = torch.eye(3, dtype=R.dtype, device=R.device)
        v = v + ((R[:, 1:] - eye).reshape(B, 135) @ self.posedirs).view(B, 778, 3)
        T = [None] * 16
        for i in range(16):
            A = torch.zeros(B, 4, 4, dtype=R.dtype, device=R.device)
            A[:, :3, :3], A[:, 3, 3] = R[:, i], 1
            p = self.parents[i]
            A[:, :3, 3] = J[:, i] - (J[:, p] if p >= 0 else 0)
            T[i] = A if p < 0 else T[p] @ A
        T = torch.stack(T, 1)
        Rg, Jp = T[:, :, :3, :3], T[:, :, :3, 3]
        tg = Jp - torch.einsum("bjcd,bjd->bjc", Rg, J)
        Wr = torch.einsum("vj,bjcd->bvcd", self.weights, Rg)
        Wt = torch.einsum("vj,bjc->bvc", self.weights, tg)
        v = torch.einsum("bvcd,bvd->bvc", Wr, v) + Wt
        return v, torch.cat([Jp, v[:, TIPS]], 1)

    def pca_to_rotmats(self, rot, pca):
        """DexYCB/manopth parameters -> the 16 absolute rotation matrices."""
        pose = torch.cat([rot, self.mean + pca @ self.comps], 1).view(-1, 16, 3)
        return _rodrigues(pose)


def state_to_mesh(x, mano, r_h):
    """Unnormalized state (B,109), r_h (B,) -> verts (B,778,3), joints (B,21,3) in the hand crop frame (metres)."""
    B = x.shape[0]
    R = torch.cat([rot6d_to_rotmat(x[:, SL_GO]).view(B, 1, 3, 3), rot6d_to_rotmat(x[:, SL_POSE].reshape(B, 15, 6))], 1)
    v, j = mano.forward_rotmat(R, x[:, SL_BETA])
    off = x[:, SL_T] * r_h.view(B, 1) - j[:, 0]
    return v + off[:, None], j + off[:, None]


def crop_to_camera(p, R_h, left):
    """Hand crop frame -> camera frame: un-mirror (left), then R_h^T. p (B,N,3), R_h (B,3,3), left (B,) bool."""
    s = torch.ones(p.shape[0], 1, 3, dtype=p.dtype, device=p.device)
    s[left, :, 0] = -1
    return torch.einsum("bnc,bcd->bnd", p * s, R_h)


def camera_to_crop(p, R_h, left):
    s = torch.ones(p.shape[0], 1, 3, dtype=p.dtype, device=p.device)
    s[left, :, 0] = -1
    return torch.einsum("bdc,bnc->bnd", R_h, p) * s


class Normalizer(torch.nn.Module):
    def __init__(self, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(STATE_DIM) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer("std", torch.ones(STATE_DIM) if std is None else torch.as_tensor(std).float())

    def norm(self, x):
        return (x - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean


def _kabsch(A, B):
    """Rotation R (B,3,3) minimizing |R a - b| for centred point sets A, B (B,N,3)."""
    H = torch.einsum("bni,bnj->bij", A - A.mean(1, keepdim=True), B - B.mean(1, keepdim=True))
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return Vt.transpose(1, 2) @ D @ U.transpose(1, 2)


def _aa_from_rotmat(R):
    """(B,3,3) -> axis-angle (B,3), away from angle pi."""
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    th = torch.acos(cos)
    w = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    return w * (th / (2 * torch.sin(th).clamp(min=1e-6)))[:, None]


def fit_mano_params(mano, V, iters=600, lr=0.02, refine=200):
    """Fit RIGHT-hand MANO to target vertices V (B,778,3) metres with known correspondence. Returns dict of
    rotmats (B,16,3,3), betas (B,10), wrist (B,3), err_mm (B,) mean vertex error, max_mm (B,)."""
    dev = V.device
    B = V.shape[0]
    z45 = torch.zeros(B, 45, device=dev)
    z10 = torch.zeros(B, 10, device=dev)
    v0, _ = mano(torch.zeros(B, 3, device=dev), z45, z10, torch.zeros(B, 3, device=dev))
    Rk = _kabsch(v0, V)
    rot = _aa_from_rotmat(Rk).detach().clone().requires_grad_(True)
    trans = (V.mean(1) - torch.einsum("bij,bj->bi", Rk, v0.mean(1))).detach().clone()
    # MANO rotates about J0, not the origin: start the translation from the Kabsch fit about the centroid
    J0 = torch.einsum("v,bvc->bc", mano.J_regressor[0], v0)
    trans = (trans + torch.einsum("bij,bj->bi", Rk, J0) - J0).detach().clone().requires_grad_(True)
    pca = z45.clone().requires_grad_(True)
    betas = z10.clone().requires_grad_(True)
    opt = torch.optim.Adam([rot, pca, betas, trans], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for _ in range(iters):
        v, _ = mano(rot, pca, betas, trans)
        loss = ((v - V) ** 2).sum(-1).mean(1).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    if refine:
        lb = torch.optim.LBFGS([rot, pca, betas, trans], lr=1, max_iter=refine, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            v, _ = mano(rot, pca, betas, trans)
            lo = ((v - V) ** 2).sum(-1).mean(1).sum() * 1e4
            lo.backward()
            return lo
        lb.step(closure)
    with torch.no_grad():
        v, j = mano(rot, pca, betas, trans)
        e = (v - V).norm(dim=-1) * 1000
        return {"rotmats": mano.pca_to_rotmats(rot, pca), "betas": betas.detach(), "wrist": j[:, 0],
                "err_mm": e.mean(1), "max_mm": e.max(1).values, "rot": rot.detach(), "pca": pca.detach(),
                "trans": trans.detach()}


def params_to_state(rotmats, betas, wrist, r_h):
    """-> unnormalized state (B,109): wrist / r_h is the translation part."""
    B = rotmats.shape[0]
    return torch.cat([rotmat_to_rot6d(rotmats[:, 0]), rotmat_to_rot6d(rotmats[:, 1:]).reshape(B, 90), betas,
                      wrist / r_h.view(B, 1)], 1)


def mpjpe(a, b):
    return (a - b).norm(dim=-1).mean(-1)


def pa_mpjpe(a, b):
    """Procrustes-aligned (similarity) mean joint error per sample; a, b (B,J,3)."""
    ma, mb = a.mean(1, keepdim=True), b.mean(1, keepdim=True)
    A, Bc = a - ma, b - mb
    H = torch.einsum("bni,bnj->bij", A, Bc)
    U, S, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    s = (S * D.diagonal(dim1=-2, dim2=-1)).sum(-1) / (A ** 2).sum((1, 2))
    al = s[:, None, None] * torch.einsum("bij,bnj->bni", R, A) + mb
    return (al - b).norm(dim=-1).mean(-1)


def np32(x):
    return np.asarray(x, np.float32)
