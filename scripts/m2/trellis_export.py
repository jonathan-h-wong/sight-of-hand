"""GLB export of one TRELLIS.2 mesh in its own process (trellis_assets.py runs it under a memory watchdog).

o_voxel's to_glb occasionally takes > 120 GB host memory on one object; in a child process that only loses the object.
"""
import sys

import o_voxel
import torch

src, dst, remesh = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = torch.load(src, weights_only=False)
glb = o_voxel.postprocess.to_glb(
    vertices=m["vertices"].cuda(), faces=m["faces"].cuda(), attr_volume=m["attrs"].cuda(), coords=m["coords"].cuda(),
    attr_layout=m["layout"], voxel_size=m["voxel_size"], aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target=200000, texture_size=2048, remesh=bool(remesh), remesh_band=1, remesh_project=0, verbose=True)
glb.export(dst, extension_webp=False)
print("export ok", flush=True)
