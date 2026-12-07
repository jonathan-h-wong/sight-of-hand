"""Paired Pixal3D hand-object flow (stage 1): one frozen DiT, gated hand/object LoRA adapters, geometric feature
exchange every 4th block. Spec: "Paired Pixal3D hand-object flow (stage 1) spec" (claude.ai artifact A4DjZAgbzZRQq82mi6MFSr).

Batch layout everywhere: pairs, [hand_0, obj_0, hand_1, obj_1, ...]; sample i's partner is i ^ 1. With classifier-free
guidance the conditioned and unconditioned batches are separate forwards or one concatenation of whole pairs; either
way pairs stay adjacent.
"""
HAND, OBJ = 0, 1
PARTS = ("hand", "obj")
