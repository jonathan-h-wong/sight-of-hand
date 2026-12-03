"""MANO from 21 joints: batched inverse kinematics on sight_of_hand.b0.mano_fit.Mano (rotation, 45-d pose PCA, 10
shape, translation), many random starts, Adam on the joint L2 plus small pose / shape priors. Used to turn the joint
probe's predicted joints into a hand mesh for surface and penetration metrics.

    perm = dexycb_to_mano_perm(mano, gt_verts, dexycb_joints)   # once, from any GT frame
    verts, joints = fit_joints(mano, J_mano_order)              # (B,21,3) metres -> (B,778,3), (B,21,3)
"""
import numpy as np
import torch

from sight_of_hand.b0.mano_fit import _rand_rots


def dexycb_to_mano_perm(mano, verts, dexycb_joints, tol=0.015):
    """Index list p with dexycb_joints[p] in Mano joint order, matched one to one (Hungarian) on a GT frame against the
    joints regressed from its MANO-topology verts (regressed vs kinematic joints differ by a few mm, so a tolerance)."""
    from scipy.optimize import linear_sum_assignment
    jm = mano.joints_of(np.asarray(verts, np.float64))
    d = np.linalg.norm(jm[:, None] - np.asarray(dexycb_joints)[None], axis=-1)
    r, c = linear_sum_assignment(d)
    p = c[np.argsort(r)]
    worst = d[np.arange(len(p)), p].max()
    if worst > tol:
        raise ValueError(f"joint orders do not match (worst matched distance {worst * 1000:.1f} mm)")
    return p


def fit_joints(mano, J, n_starts=16, iters=400, lr=0.05, w_pose=1e-3, w_beta=1e-2, seed=0):
    """J (B,21,3) metres in Mano joint order -> best verts (B,778,3), joints (B,21,3), per-frame RMS joint error (m)."""
    dev = mano.v_template.device
    J = torch.as_tensor(J, dtype=torch.float32, device=dev)
    B, S = J.shape[0], n_starts
    Jr = J.repeat_interleave(S, 0)
    rot = torch.as_tensor(_rand_rots(B * S, seed), dtype=torch.float32, device=dev).requires_grad_(True)
    pca = torch.zeros(B * S, 45, device=dev, requires_grad=True)
    betas = torch.zeros(B * S, 10, device=dev, requires_grad=True)
    with torch.no_grad():
        _, j0 = mano(rot, pca, betas, torch.zeros(B * S, 3, device=dev))
    trans = (Jr[:, 0] - j0[:, 0]).clone().requires_grad_(True)
    opt = torch.optim.Adam([rot, pca, betas, trans], lr=lr)
    for it in range(iters):
        if it == iters // 2:
            for g in opt.param_groups:
                g["lr"] = lr / 5
        _, jp = mano(rot, pca, betas, trans)
        e = (jp - Jr).pow(2).sum(-1).mean(-1) * 1e6  # mm^2, so the priors are weighed against millimetres
        loss = e.sum() + w_pose * pca.pow(2).sum() + w_beta * betas.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        v, jp = mano(rot, pca, betas, trans)
        e = (jp - Jr).pow(2).sum(-1).mean(-1).view(B, S)
        best = e.argmin(1) + torch.arange(B, device=dev) * S
        return (v[best].cpu().numpy(), jp[best].cpu().numpy(), e.view(-1)[best].sqrt().cpu().numpy())
