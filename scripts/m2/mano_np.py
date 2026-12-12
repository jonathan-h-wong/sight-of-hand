"""Minimal numpy MANO (zero shape, full 45-d axis-angle pose + the hand mean) for local development of the scene
builder where hoiaudit (sight-of-hand-eval) is not installed. Production builds use hoiaudit.sources.common.mano;
this is only a stand-in with the same call signature: mano(betas, rot (N,3), pose (N,45), trans (N,3)) -> (N,778,3).
"""
import pickle
from pathlib import Path

import numpy as np


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        self.__dict__.update(s if isinstance(s, dict) else {})


class _U(pickle.Unpickler):
    def find_class(self, m, n):
        if m.startswith("chumpy"):
            return _Stub
        return super().find_class(m, n)


def _rod(r):
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    k = r / np.maximum(th, 1e-12)
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * K @ K


class Mano:
    def __init__(self, model_dir, side="right", flat_hand_mean=False):
        d = _U(open(Path(model_dir) / f"MANO_{side.upper()}.pkl", "rb"), encoding="latin1").load()
        self.v_template = np.asarray(d["v_template"], np.float64)
        self.posedirs = np.asarray(d["posedirs"], np.float64)
        jr = d["J_regressor"]
        self.J_regressor = np.asarray(jr.todense() if hasattr(jr, "todense") else jr, np.float64)
        self.weights = np.asarray(d["weights"], np.float64)
        self.parents = np.asarray(d["kintree_table"])[0].astype(int)
        self.faces = np.asarray(d["f"], np.int64)
        self.mean = np.zeros(45) if flat_hand_mean else np.asarray(d["hands_mean"], np.float64)

    def __call__(self, betas, rot, pose, trans):
        N = len(rot)
        full = np.concatenate([rot, pose + self.mean], 1).reshape(N, 16, 3)
        Rm = _rod(full)
        J = self.J_regressor @ self.v_template
        pf = (Rm[:, 1:] - np.eye(3)).reshape(N, -1)
        V = self.v_template[None] + np.einsum("vck,nk->nvc", self.posedirs, pf)
        G = np.zeros((N, 16, 4, 4))
        for j in range(16):
            T = np.eye(4)[None].repeat(N, 0)
            T[:, :3, :3] = Rm[:, j]
            T[:, :3, 3] = J[j] - (J[self.parents[j]] if j else 0)
            G[:, j] = T if j == 0 else G[:, self.parents[j]] @ T
        Gr = G.copy()
        Gr[:, :, :3, 3] -= np.einsum("njab,jb->nja", G[:, :, :3, :3], J)
        A = np.einsum("vj,njab->nvab", self.weights, Gr)
        Vh = np.einsum("nvab,nvb->nva", A[..., :3, :3], V) + A[..., :3, 3]
        return Vh + trans[:, None]
