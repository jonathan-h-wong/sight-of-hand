"""Explicit geometry passed between the branches (spec, "Exchange between the branches"). Torch, batched, no grad needed.

Hand -> object (C_HAND = 21 per stage 1 token): the hand mesh (camera frame) against the centres of the 16^3 stage 1
tokens of the OBJECT crop cube:
  0      tanh(signed distance / 2 cm)   sign from the nearest vertex's normal (negative = inside the hand), within
                                        3 cm; outside beyond
  1      exp(-distance / 1 cm)          proximity
  2:18   one-hot MANO part of the nearest vertex (argmax skinning weight, 16 parts)
  18:21  that vertex's coordinate in the unposed mean template (/ 10 cm)
Far from the hand the features saturate (spec, "No contact"). These ride on the proj tensor (sight_of_hand.joint.
dit_patch), so classifier-free dropout zeroes them with the image.

Object -> hand (C_OBJ = 4 per HaMeR image token): the object's occupied 64^3 cells (decoded x0_hat, camera frame) moved
into the hand crop (mirrored for a left hand) and projected through its camera onto the ViT's 16 x 12 patch grid
(the 256 x 192 centre of the 256 x 256 crop, as HaMeR's backbone sees it):
  0      occupancy (any cell projects into the patch)
  1      log1p(cell count) / 5
  2      nearest cell depth relative to the hand: (z / r_h - 1) / 0.1, clipped to [-3, 3]
  3      mean cell depth, same units
"""
import torch

C_HAND, C_OBJ = 21, 4
GRID_HW = (16, 12)


def vertex_normals(V, F):
    """V (B,N,3), F (M,3) long -> unit vertex normals (B,N,3)."""
    a, b, c = V[:, F[:, 0]], V[:, F[:, 1]], V[:, F[:, 2]]
    fn = torch.cross(b - a, c - a, dim=-1)
    n = torch.zeros_like(V)
    for k in range(3):
        n.index_add_(1, F[:, k], fn)
    return torch.nn.functional.normalize(n, dim=-1)


def token_centres(geo_R, geo_r, geo_L, res=16):
    """Camera-frame centres of the res^3 cube cells of crop geometries (batched): R (B,3,3), r (B,), L_n (B,)
    -> (B, res^3, 3), at the points ProjGrid samples the image for each token: linspace(-0.5, 0.5, res) per grid
    axis (corners included, not cell centres), x slowest (meshgrid 'ij'), the DiT's token order."""
    dev, dt = geo_R.device, geo_R.dtype
    ax = torch.linspace(-0.5, 0.5, res, device=dev, dtype=dt)
    g = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    return grid_to_cam(g[None].expand(geo_R.shape[0], -1, -1), geo_R, geo_r, geo_L)


def grid_to_cam(g, R, r, L):
    """Batched torch port of sight_of_hand.b0.crop.grid_to_cam: g (B,N,3) in [-0.5, 0.5], crop rotation R (B,3,3),
    distance r (B,), cube side L (B,) -> camera frame (B,N,3). Grid -> normalized crop camera is
    (g_x L, -g_y L, 1 - g_z L) (B0's world <-> grid rotation with D_n = 1), then times r, then p = R^T q."""
    L = L.view(-1, 1)
    qn = torch.stack([g[..., 0] * L, -g[..., 1] * L, 1.0 - g[..., 2] * L], -1)
    return torch.einsum("bnc,bcd->bnd", qn * r.view(-1, 1, 1), R)


def cam_to_grid(p, R, r, L):
    """Inverse of grid_to_cam."""
    q = torch.einsum("bdc,bnc->bnd", R, p) / r.view(-1, 1, 1)
    L = L.view(-1, 1)
    return torch.stack([q[..., 0] / L, -q[..., 1] / L, (1.0 - q[..., 2]) / L], -1)


def hand_token_features(hv, hnormals, part_onehot, template, tok_xyz, chunk=1024):
    """hv (B,778,3), hnormals (B,778,3) camera frame; part_onehot (778,16); template (778,3); tok_xyz (B,T,3)
    -> (B,T,C_HAND)."""
    out = []
    for s in range(0, tok_xyz.shape[1], chunk):
        q = tok_xyz[:, s:s + chunk]
        d = torch.cdist(q, hv)
        dm, idx = d.min(-1)
        nv = torch.gather(hv, 1, idx[..., None].expand(-1, -1, 3))
        nn_ = torch.gather(hnormals, 1, idx[..., None].expand(-1, -1, 3))
        sgn = torch.sign(((q - nv) * nn_).sum(-1))
        sgn = torch.where((sgn == 0) | (dm > 0.03), torch.ones_like(sgn), sgn)  # the normal sign means little far away
        f = [torch.tanh(sgn * dm / 0.02)[..., None], torch.exp(-dm / 0.01)[..., None],
             part_onehot[idx], template[idx] / 0.1]
        out.append(torch.cat(f, -1))
    return torch.cat(out, 1)


def obj_patch_features(occ_logits, oR, o_r, oL, hR, left, h_r, hK, thr=0.0):
    """occ_logits (B,1,64,64,64) decoded object occupancy in its crop cube; object crop (oR, o_r, oL); hand crop
    rotation hR (B,3,3), left (B,) bool, distance h_r (B,), intrinsics hK (B,3,3) of the 256 x 256 hand crop
    -> (B, 192, C_OBJ)."""
    B = occ_logits.shape[0]
    Hg, Wg = GRID_HW
    dev, dt = occ_logits.device, torch.float32
    out = torch.zeros(B, Hg * Wg, C_OBJ, device=dev, dtype=dt)
    ax = (torch.arange(64, device=dev, dtype=dt) + 0.5) / 64 - 0.5
    for b in range(B):
        idx = (occ_logits[b, 0] > thr).nonzero()
        if len(idx) == 0:
            continue
        g = ax[idx]
        p = grid_to_cam(g[None], oR[b:b + 1].to(dt), o_r[b:b + 1].to(dt), oL[b:b + 1].to(dt))[0]
        q = p @ hR[b].to(dt).T
        if bool(left[b]):
            q = q * torch.tensor([-1.0, 1.0, 1.0], device=dev)
        z = q[:, 2].clamp(min=1e-4)
        uv = (q @ hK[b].to(dt).T)[:, :2] / z[:, None]
        col = torch.floor((uv[:, 0] - 32) / 16).long()  # the ViT sees columns 32..224 of the 256 crop
        row = torch.floor(uv[:, 1] / 16).long()
        ok = (col >= 0) & (col < Wg) & (row >= 0) & (row < Hg)
        if not ok.any():
            continue
        cell = row[ok] * Wg + col[ok]
        rel = ((z[ok] / h_r[b] - 1) / 0.1).clamp(-3, 3)
        cnt = torch.zeros(Hg * Wg, device=dev).index_add_(0, cell, torch.ones_like(rel))
        sm = torch.zeros(Hg * Wg, device=dev).index_add_(0, cell, rel)
        mn = torch.full((Hg * Wg,), 3.0, device=dev).scatter_reduce_(0, cell, rel, reduce="amin")
        has = cnt > 0
        out[b, :, 0] = has.float()
        out[b, :, 1] = torch.log1p(cnt) / 5
        out[b, :, 2] = torch.where(has, mn, torch.zeros_like(mn))
        out[b, :, 3] = torch.where(has, sm / cnt.clamp(min=1), torch.zeros_like(sm))
    return out


def mano_part_onehot(weights):
    """(778,16) skinning weights -> one-hot of the argmax part."""
    return torch.nn.functional.one_hot(weights.argmax(1), 16).float()
