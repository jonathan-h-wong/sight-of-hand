"""Convert GraspKit's 16-joint MANO URDF hand (robokit mano_hand) poses to MANO parameters.

The URDF's links were cut from the MANO mean hand and numbered in MANO's joint order (link_0 wrist, 1-3 index,
4-6 middle, 7-9 little, 10-12 ring, 13-15 thumb, tips 16-20 = thumb, index, middle, ring, little), so each link is
one MANO joint. Closed form, no optimisation:
  A      rigid map MANO rest frame -> URDF rest frame (Kabsch on the 21 rest keypoints)
  M_i    motion of link i from rest to the posed frame (FK)
  G_i  = M_i.R A.R  global joint rotations in the world; local pose theta_i = G_parent^T G_i
  transl so the wrist lands on the posed link_0.
Shape: betas = 0 (the URDF is the mean hand).

  python graspkit_to_mano.py --mano <dir with MANO_RIGHT.pkl> --check   # rest alignment + random-pose errors
"""

import argparse
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from sight_of_hand.b0.mano_fit import Mano  # noqa: E402

LINKS = [f"link_{i}" for i in range(16)] + [f"link_{i}_tip" for i in range(16, 21)]


def kabsch(P, Q):
    """R, t minimising |R P + t - Q|."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


class UrdfToMano:
    def __init__(self, mano_dir, device="cpu"):
        from graspkit.configs.robot.mano import mano_right
        from graspkit.robot.grasp_robot import GraspRobot

        self.robot = GraspRobot.from_config(mano_right, load_meshes=True)
        self.idx = [self.robot.spec.link_names.index(n) for n in LINKS]
        self.mano = Mano(mano_dir).to(device)
        z = torch.zeros(1, 3)
        _, J0 = self.mano_full(z, torch.zeros(1, 45), z)
        self.J0 = J0[0].numpy()
        T0 = self.fk(np.zeros((1, 22)))[0]
        self.T0 = T0
        self.AR, self.At = kabsch(self.J0, T0[:, :3, 3])
        self.rest_err = np.linalg.norm((self.J0 @ self.AR.T + self.At) - T0[:, :3, 3], axis=1)
        self.parents = self.mano.parents

    def fk(self, q):
        T = self.robot.forward_kinematics_torch(torch.as_tensor(q, dtype=torch.float32)).numpy()
        return T[:, self.idx]  # (N, 21, 4, 4)

    def mano_full(self, rot, pose45, trans):
        """MANO with a full 45-d local pose (the repo layer takes PCA coefficients with hands_mean added)."""
        pca = (pose45 - self.mano.mean) @ torch.linalg.inv(self.mano.comps)
        return self.mano(rot, pca, torch.zeros(len(rot), 10), trans)

    def convert(self, q):
        """q (N, 22) floating qpos -> dict(global_orient (N,3), hand_pose (N,45), transl (N,3)), MANO world frame."""
        T = self.fk(q)
        M = T @ np.linalg.inv(self.T0)[None]  # (N, 21, 4, 4) rest -> posed motion per link
        G = M[:, :16, :3, :3] @ self.AR[None, None]
        loc = np.empty_like(G)
        loc[:, 0] = G[:, 0]
        for i in range(1, 16):
            loc[:, i] = np.swapaxes(G[:, self.parents[i]], 1, 2) @ G[:, i]
        rv = Rotation.from_matrix(loc.reshape(-1, 3, 3)).as_rotvec().reshape(len(q), 16, 3)
        J0w = self.J0[0]
        transl = np.einsum("nij,j->ni", M[:, 0, :3, :3], self.AR @ J0w + self.At) + M[:, 0, :3, 3] - J0w
        return dict(global_orient=rv[:, 0], hand_pose=rv[:, 1:].reshape(len(q), 45), transl=transl,
                    urdf_keypoints=T[:, :, :3, 3])

    def mano_verts(self, p):
        v, j = self.mano_full(torch.as_tensor(p["global_orient"], dtype=torch.float32),
                              torch.as_tensor(p["hand_pose"], dtype=torch.float32),
                              torch.as_tensor(p["transl"], dtype=torch.float32))
        return v.numpy(), j.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mano", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--npz", default="", help="trial npz: convert grasp_qpos and report keypoint error")
    a = ap.parse_args()
    c = UrdfToMano(a.mano)
    print("rest keypoint error (mm): mean %.2f max %.2f" % (1e3 * c.rest_err.mean(), 1e3 * c.rest_err.max()))
    if a.check:
        lim = c.robot.actuated_joint_limits_torch.numpy()
        rng = np.random.default_rng(0)
        q = np.zeros((64, 22))
        q[:, :3] = rng.normal(0, 0.1, (64, 3))
        q[:, 3:6] = rng.uniform(-np.pi, np.pi, (64, 3))
        q[:, 6:] = rng.uniform(lim[:, 0], lim[:, 1], (64, 16))
        p = c.convert(q)
        _, j = c.mano_verts(p)
        e = np.linalg.norm(j - p["urdf_keypoints"], axis=-1)
        print("random poses keypoint error (mm): mean %.2f p95 %.2f max %.2f" %
              (1e3 * e.mean(), 1e3 * np.percentile(e, 95), 1e3 * e.max()))
    if a.npz:
        d = np.load(a.npz)
        p = c.convert(d["grasp_qpos"])
        _, j = c.mano_verts(p)
        e = np.linalg.norm(j - p["urdf_keypoints"], axis=-1)
        print("grasps keypoint error (mm): mean %.2f max %.2f" % (1e3 * e.mean(), 1e3 * e.max()))


if __name__ == "__main__":
    main()
