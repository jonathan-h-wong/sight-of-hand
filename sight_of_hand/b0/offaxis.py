"""C1 "unwarped" variant: the C1 part cube (sight_of_hand.b0.crop), conditioned on the ORIGINAL padded frame (B0's
renders_cond image and camera_angle_x) through the real camera, which looks off-axis at the cube.

The cube and its latents are exactly C1's (no re-encode). C1 rotates a virtual camera to look at the part centre and
resamples the image into it; here the image is left alone and the real camera's pose relative to the cube is given to
ProjGrid instead. Both cameras share the optical centre, so in the cube's world frame the real camera sits where the
stock front camera sits (distance 1) but is rotated by R^T:

  c2w = [[ Mrot R F, (0, -1, 0) ]]    F = diag(1, -1, -1) (Blender camera -> OpenCV), R = the C1 look-at rotation,
                                      Mrot q = (q_x, q_z, -q_y) (OpenCV look-at camera -> Pixal3D world, B0 geometry)
With R = I this is the stock front_transform_matrix.

Pixal3D's single-view path ignores the pose: the dataset drops transform_matrix ("Do NOT pass transform_matrix to
ProjGrid") and ProjGrid asserts it is None. install() patches both at runtime (no Pixal3D fork):
  - ProjGrid.forward -> ProjGridMV.forward (Pixal3D's own multi-view variant, identical but for the assert), plus a
    module-level pose override for inference calls that cannot pass a pose (set_pose / clear_pose)
  - ViewImageConditionedMixin.get_instance additionally returns the frame's transform_matrix when the frame is marked
    "offaxis": true in transforms.json (the trainer already forwards batch['transform_matrix'] to the image encoder)
"""
import json
import os

import numpy as np

F_BL = np.diag([1.0, -1.0, -1.0])
M_ROT = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
_POSE = {"T": None}


def c2w(R):
    """Blender camera-to-world of the real camera in the C1 cube's world frame (4x4)."""
    T = np.eye(4)
    T[:3, :3] = M_ROT @ np.asarray(R, np.float64) @ F_BL
    T[:3, 3] = [0.0, -1.0, 0.0]
    return T


def set_pose(T):
    import torch
    _POSE["T"] = torch.as_tensor(np.asarray(T), dtype=torch.float32)


def clear_pose():
    _POSE["T"] = None


def install():
    import torch
    from pixal3d.datasets import components
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as icp
    if getattr(icp.ProjGrid, "_b0_offaxis", False):
        return
    mv_forward = icp.ProjGridMV.forward

    def forward(self, features_map, camera_angle_x, distance, mesh_scale, transform_matrix=None, BHWC=True):
        if transform_matrix is None and _POSE["T"] is not None:
            B = features_map.shape[0]
            transform_matrix = _POSE["T"].to(features_map.device)[None].expand(B, -1, -1)
        if transform_matrix is not None and not _POSE.get("seen"):
            _POSE["seen"] = True
            print(f"[offaxis] ProjGrid using a per-frame pose, batch {tuple(transform_matrix.shape)}", flush=True)
        return mv_forward(self, features_map, camera_angle_x, distance, mesh_scale, transform_matrix, BHWC)

    icp.ProjGrid.forward = forward
    icp.ProjGrid._b0_offaxis = True
    orig = components.ViewImageConditionedMixin.get_instance

    def get_instance(self, root, instance):
        pack = orig(self, root, instance)
        with open(os.path.join(root["render_cond"], instance, "transforms.json")) as f:
            fm = json.load(f)["frames"][self._current_view_idx]
        if fm.get("offaxis"):
            pack["transform_matrix"] = torch.tensor(fm["transform_matrix"], dtype=torch.float32)
        return pack

    components.ViewImageConditionedMixin.get_instance = get_instance
