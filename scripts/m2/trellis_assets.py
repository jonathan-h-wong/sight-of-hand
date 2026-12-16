"""Generated household objects with PBR materials (GPU): text -> product image (SDXL) -> 3D asset (TRELLIS.2, PBR GLB).

Pilot for replacing / supplementing the filtered Objaverse objects: everyday graspable objects with printed labels and
real materials, including look-alike pairs (the DexYCB neighbour-merging failure). Per object: the SDXL image
(<out>/images), a GLB with base colour / metallic / roughness maps (<out>/glb, unit cube, real size in
objects.parquet) and four PBR-lit views (<out>/views); a contact sheet <out>/sheet.jpg.

    python trellis_assets.py --trellis /workspace/TRELLIS.2 --pipeline /workspace/tr2_4b --out /workspace/out
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# name, prompt, longest side in metres, look-alike group
OBJECTS = [
    ("mug_white", "a white ceramic coffee mug with a handle", 0.12, "mug"),
    ("mug_blue", "a blue glazed ceramic coffee mug with a handle", 0.12, "mug"),
    ("can_soup", "a tin can of tomato soup with a red and white paper label", 0.10, "can"),
    ("can_soda", "an aluminium soda can with a colourful printed design", 0.12, "can"),
    ("box_cereal", "a cardboard cereal box with colourful printed packaging", 0.30, "box"),
    ("box_cracker", "a cardboard box of crackers with printed packaging", 0.21, "box"),
    ("bottle_soap", "a plastic dish soap bottle with a flip cap and a label", 0.22, "bottle"),
    ("bottle_spray", "a plastic spray cleaner bottle with a trigger nozzle and a label", 0.27, "bottle"),
    ("bottle_ketchup", "a red plastic ketchup squeeze bottle with a label", 0.20, ""),
    ("banana", "a ripe yellow banana", 0.19, ""),
    ("apple", "a red apple", 0.08, ""),
    ("bowl_plastic", "a green plastic mixing bowl", 0.20, ""),
    ("jar_jam", "a glass jar of strawberry jam with a metal lid and a paper label", 0.10, ""),
    ("remote", "a black tv remote control with buttons", 0.18, ""),
    ("drill", "a cordless power drill with a battery pack", 0.25, ""),
    ("toothpaste", "a tube of toothpaste", 0.19, ""),
    ("water_bottle", "a clear plastic water bottle with a blue cap and a label", 0.22, ""),
    ("coffee_tin", "a metal coffee tin with a printed label and a plastic lid", 0.15, ""),
    ("sponge", "a kitchen sponge, yellow with a green scrubbing side", 0.10, ""),
    ("pitcher", "a plastic water pitcher with a handle", 0.24, ""),
]
STYLE = ("product photo of {p}, the whole object in view, centred, three-quarter view from slightly above, "
         "isolated on a plain white background, soft studio lighting, sharp focus, photorealistic")
NEG = "cropped, cut off, multiple objects, hands, people, text overlay, watermark, cartoon, illustration, blurry"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trellis", required=True, help="TRELLIS.2 checkout")
    ap.add_argument("--pipeline", required=True, help="local TRELLIS.2-4B snapshot (pipeline.json edited)")
    ap.add_argument("--pipeline-type", default="1024_cascade")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    out = Path(a.out)
    for s in ("images", "glb", "views"):
        (out / s).mkdir(parents=True, exist_ok=True)
    objs = OBJECTS[:a.limit] if a.limit else OBJECTS

    # 1. text -> image (SDXL base), then free the GPU
    from diffusers import StableDiffusionXLPipeline
    sd = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16,
                                                   variant="fp16", use_safetensors=True).to("cuda")
    t0 = time.time()
    for i, (name, prompt, _, _) in enumerate(objs):
        if (out / "images" / f"{name}.png").exists():
            continue
        g = torch.Generator("cuda").manual_seed(a.seed + i)
        im = sd(STYLE.format(p=prompt), negative_prompt=NEG, num_inference_steps=30, guidance_scale=6.0, generator=g,
                width=1024, height=1024).images[0]
        im.save(out / "images" / f"{name}.png")
    print(f"images: {len(objs)} in {time.time() - t0:.0f}s", flush=True)
    del sd
    torch.cuda.empty_cache()

    # 2. image -> PBR asset (TRELLIS.2)
    sys.path.insert(0, a.trellis)
    import cv2
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.renderers import EnvMap
    from trellis2.utils import render_utils
    # simple studio environment (bright sky, grey floor): the repo's example HDRI is a Git LFS pointer in a plain clone
    el = np.linspace(1, -1, 256)[:, None, None]
    sky = np.clip(0.35 + 0.9 * np.clip(el, 0, 1) ** 0.5, 0, None) * np.ones((256, 512, 3))
    sky[el[:, 0, 0] < 0] = 0.25
    env = EnvMap(torch.tensor(sky.astype(np.float32), device="cuda"))
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(a.pipeline)
    pipe.cuda()
    rows = []
    for name, prompt, size_m, group in objs:
        ts = time.time()
        try:
            mesh = pipe.run(Image.open(out / "images" / f"{name}.png"), seed=a.seed, pipeline_type=a.pipeline_type)[0]
            mesh.simplify(16777216)
            res = render_utils.render_video(mesh, envmap=env, resolution=512, num_frames=8, r=2, fov=40, verbose=False)
            fr = render_utils.make_pbr_vis_frames(res, resolution=512)
            Image.fromarray(np.concatenate([fr[j] for j in (0, 2, 4, 6)], 1)).save(out / "views" / f"{name}.jpg", quality=90)
            glb = o_voxel.postprocess.to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                                             coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                                             aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=200000,
                                             texture_size=2048, remesh=True, remesh_band=1, remesh_project=0,
                                             verbose=False)
            glb.export(out / "glb" / f"{name}.glb", extension_webp=False)
            ok, err = True, ""
        except Exception as e:  # noqa: BLE001 - keep going: one bad asset must not stop the pilot
            ok, err = False, repr(e)[:300]
            print(f"{name}: FAILED {err}", flush=True)
        rows.append({"name": name, "prompt": prompt, "size_m": size_m, "group": group, "ok": ok, "error": err,
                     "seconds": time.time() - ts})
        print(f"{name}: {'ok' if ok else 'failed'} {time.time() - ts:.0f}s", flush=True)
        pd.DataFrame(rows).to_parquet(out / "objects.parquet")
        torch.cuda.empty_cache()

    # 3. contact sheet: SDXL image | four PBR views
    lines = []
    for r in rows:
        im = np.asarray(Image.open(out / "images" / f"{r['name']}.png").convert("RGB").resize((512, 512)))
        v = out / "views" / f"{r['name']}.jpg"
        vv = np.asarray(Image.open(v).convert("RGB")) if v.exists() else np.zeros((512, 2048, 3), np.uint8)
        vv = np.asarray(Image.fromarray(vv).resize((vv.shape[1] * 512 // vv.shape[0], 512)))
        line = np.concatenate([im, vv], 1)
        cv2.putText(line, r["name"], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
        lines.append(line)
    sheet = np.concatenate(lines, 0)
    Image.fromarray(sheet).resize((sheet.shape[1] // 2, sheet.shape[0] // 2)).save(out / "sheet.jpg", quality=88)


if __name__ == "__main__":
    main()
