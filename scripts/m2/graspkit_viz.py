"""Render GraspKit MANO-URDF grasps with the textured generated object (pyrender, EGL) into a contact sheet.

  PYOPENGL_PLATFORM=egl python scripts/m2/graspkit_viz.py --res <trial out>/mass_real --prep prep/ --glb glb/ \
      --out sheet.jpg [--frames grasp|sim] [--only-success]

Each tile: one grasp, three views (front, side, top) or, with --frames sim, four rollout steps (approach -> lift).
"""

import argparse
import glob
import json
import os

import numpy as np
import pyrender
import torch
import trimesh
from PIL import Image, ImageDraw

from graspkit.configs.robot.mano import mano_right
from graspkit.robot.grasp_robot import GraspRobot

SKIN = (0.86, 0.66, 0.55, 1.0)


MANO_CONV = None


def hand_meshes(robot, q):
    if MANO_CONV is not None:  # our MANO mesh, posed from the URDF joints (graspkit_to_mano.py)
        v, _ = MANO_CONV.mano_verts(MANO_CONV.convert(np.asarray(q, np.float64)[None]))
        return trimesh.Trimesh(v[0], MANO_CONV.mano.faces, process=False)
    T = robot.forward_kinematics_torch(torch.as_tensor(q, dtype=torch.float32)[None])[0].numpy()
    out = []
    for i, name in enumerate(robot.spec.link_names):
        m = robot.spec.get_link_mesh(name, mode="visual", return_mesh=True)
        if m is None or len(m.faces) == 0:
            continue
        m = m.copy()
        m.apply_transform(T[i])
        out.append(m)
    return trimesh.util.concatenate(out)


def look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, eye
    return M


def pose7_to_mat(p):
    M = np.eye(4)
    M[:3, :3] = trimesh.transformations.quaternion_matrix(p[3:7])[:3, :3]
    M[:3, 3] = p[:3]
    return M


class Renderer:
    def __init__(self, size=320):
        self.r = pyrender.OffscreenRenderer(size, size)
        self.table = trimesh.creation.box((0.8, 0.8, 0.02))
        self.table.apply_translation((0, 0, -0.0101))
        self.table.visual.face_colors = (200, 200, 195, 255)

    def render(self, obj_scene, obj_T, hand, center, dist, az, el):
        s = pyrender.Scene(bg_color=(255, 255, 255, 255), ambient_light=(0.35, 0.35, 0.35))
        s.add(pyrender.Mesh.from_trimesh(self.table, smooth=False))
        for g in obj_scene:
            s.add(pyrender.Mesh.from_trimesh(g), pose=obj_T)
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=SKIN, roughnessFactor=0.7)
        s.add(pyrender.Mesh.from_trimesh(hand, material=mat))
        a, e = np.radians(az), np.radians(el)
        eye = center + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        cam = look_at(eye, center)
        s.add(pyrender.PerspectiveCamera(yfov=np.radians(40)), pose=cam)
        s.add(pyrender.DirectionalLight(intensity=3.0), pose=cam)
        s.add(pyrender.DirectionalLight(intensity=2.0), pose=look_at(np.array([0.3, -0.3, 1.0]), (0, 0, 0)))
        im, _ = self.r.render(s)
        return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True, help="dir of <name>.npz from graspkit_trial.py (or a single npz)")
    ap.add_argument("--prep", required=True)
    ap.add_argument("--glb", default="", help="raw GLBs, only if prep has no visual.glb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-object", type=int, default=2)
    ap.add_argument("--frames", default="grasp", choices=["grasp", "sim"])
    ap.add_argument("--only-success", type=int, default=1)
    ap.add_argument("--objects", default="")
    ap.add_argument("--size", type=int, default=260)
    ap.add_argument("--mano", default="", help="MANO model dir: draw the MANO mesh instead of the URDF links")
    a = ap.parse_args()
    if a.mano:
        global MANO_CONV
        from graspkit_to_mano import UrdfToMano
        MANO_CONV = UrdfToMano(a.mano)
    robot = GraspRobot.from_config(mano_right, load_meshes=True)
    R = Renderer(a.size)
    files = sorted(glob.glob(os.path.join(a.res, "*.npz"))) if os.path.isdir(a.res) else [a.res]
    if a.objects:
        keep = set(a.objects.split(","))
        files = [f for f in files if os.path.basename(f)[:-4] in keep]
    rows = []
    for f in files:
        name = os.path.basename(f)[:-4]
        d = np.load(f, allow_pickle=True)
        meta = json.load(open(os.path.join(a.prep, name, "meta.json")))
        vis = os.path.join(a.prep, name, "visual.glb")
        if os.path.exists(vis):  # main object only, already in the resting pose
            geoms, T0 = [trimesh.load(vis, force="mesh")], np.eye(4)
        else:
            glb = trimesh.load(os.path.join(a.glb, f"{name}.glb"))
            geoms = [g.copy().apply_transform(glb.graph.get(n)[0]) for n in glb.graph.nodes_geometry
                     for g in [glb.geometry[glb.graph.get(n)[1]]]]
            T0 = np.asarray(meta["transform"])
        rest_z = float(np.asarray(meta["extents_m"])[2])
        ok = d["filter_ok"] & d["mp_ok"] & (d["sim_success"] if "sim_success" in d else True)
        idx = np.flatnonzero(ok) if a.only_success else np.arange(len(ok))
        if len(idx) == 0:
            idx = np.arange(len(ok))
        # spread picks over approach directions: sort by wrist azimuth
        wrist = d["grasp_qpos"][idx, :3]
        idx = idx[np.argsort(np.arctan2(wrist[:, 1], wrist[:, 0]))]
        picks = idx[np.linspace(0, len(idx) - 1, min(a.per_object, len(idx))).astype(int)]
        size = max(meta["extents_m"])
        center = np.array([0.0, 0.0, rest_z / 2])
        dist = 2.2 * max(size, 0.1) + 0.15
        for k in picks:
            tiles = []
            if a.frames == "grasp":
                hand = hand_meshes(robot, d["grasp_qpos"][k])
                az0 = np.degrees(np.arctan2(d["grasp_qpos"][k, 1], d["grasp_qpos"][k, 0]))
                for az, el in ((az0 + 60, 25), (az0 - 60, 25), (az0 + 90, 70)):
                    tiles.append(R.render(geoms, T0, hand, center, dist, az, el))
            else:
                q, op = d["sim_qpos"][k], d["sim_obj_pose"][k]
                az0 = np.degrees(np.arctan2(d["grasp_qpos"][k, 1], d["grasp_qpos"][k, 0])) + 70
                for t in np.linspace(0, len(q) - 1, 4).astype(int):
                    obj_T = pose7_to_mat(op[t]) @ np.linalg.inv(pose7_to_mat(op[0])) @ T0
                    tiles.append(R.render(geoms, obj_T, hand_meshes(robot, q[t]), center, dist, az0, 25))
            row = np.concatenate(tiles, 1)
            im = Image.fromarray(row)
            lab = f"{name} #{k}"
            if "contact_force" in d:
                F = d["contact_force"][k].astype(np.float32)
                n = np.linalg.norm(F[:, :-1], axis=-1)  # (T, links)
                lab += f"  peak hand force {n.sum(1).max():.2f} N, links>0.05N at end {(n[-1] > 0.05).sum()}"
            ImageDraw.Draw(im).text((6, 4), lab, fill=(0, 0, 0))
            rows.append(np.asarray(im))
        print(name, "picked", list(picks), "of", int(ok.sum()), "ok /", len(ok), flush=True)
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    Image.fromarray(np.concatenate(rows, 0)).save(a.out, quality=88)


if __name__ == "__main__":
    main()
