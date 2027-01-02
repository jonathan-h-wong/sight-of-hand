"""Generated household objects with PBR materials (GPU): text -> product image (SDXL) -> 3D asset (TRELLIS.2, PBR GLB).

Objects come from trellis_catalog.py: look-alike groups (several mugs, cans, boxes ...) so scenes can put similar
objects side by side. Single-object control, since TRELLIS builds whatever the picture shows:
  1. prompts ask for exactly one closed object; the negative prompt bans pairs, piles, accessories, open packaging;
  2. --candidates K images per object (different seeds); background removal (BiRefNet) scores each: the number of
     sizeable foreground components (>= --min-part of the largest), whether the object touches the image border, and
     its area; the largest single-component candidate wins, else one with a dominant component whose extras are
     < --dominant of it (a brush, crumbs); the alpha is cut to that one component. Neither -> the object is skipped
     (status "no_single_image"). Two look-alikes touching each other form one component and are not caught here;
     the prompts and step 3 are the guard;
  3. after TRELLIS, the mesh is split into connected pieces; more than one piece holding >= --min-part of the surface
     -> status "multi_part" (the GLB is kept, but downstream should use only status "ok").
Per object: <out>/images/<name>.png (chosen image, RGBA), <out>/cands/<name>_k.jpg, <out>/glb/<name>.glb (unit
cube; real size = size_m in the parquet), <out>/views/<name>.jpg (four PBR-lit views), and a row in
<out>/objects_<shard>.parquet. --shard i --n-shards n splits the catalog over pods; --done lists names to skip
(resume). A contact sheet of the shard: <out>/sheet_<shard>.jpg.

    python trellis_catalog.py --out catalog.csv
    python trellis_assets.py --catalog catalog.csv --trellis /workspace/TRELLIS.2 --pipeline /workspace/tr2_4b \\
        --out /workspace/out [--shard 0 --n-shards 4] [--done done.txt]
"""
import argparse
import os
import gc
import sys
import time
import zlib
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trellis_catalog import NEG, PILOT, STYLE  # noqa: E402


def score_alpha(alpha, min_part):
    """alpha: HxW float 0-1 (background removal). -> (n sizeable components, main touches border, main area fraction,
    main mask, second-largest component / largest)."""
    import numpy as np
    from scipy import ndimage
    m = alpha > 0.5
    lab, n = ndimage.label(m)
    if n == 0:
        return 0, True, 0.0, m, 0.0
    sz = ndimage.sum(m, lab, range(1, n + 1))
    big = np.nonzero(sz >= min_part * sz.max())[0]
    main = lab == 1 + int(np.argmax(sz))
    second = float(np.sort(sz)[-2] / sz.max()) if n > 1 else 0.0
    ys, xs = np.nonzero(main)
    H, W = m.shape
    pad = 3
    border = bool(xs.min() < pad or ys.min() < pad or xs.max() >= W - pad or ys.max() >= H - pad)
    return len(big), border, float(main.mean()), main, second


def pick_candidate(cands, min_part, dominant=0.35):
    """cands: list of RGBA PIL images. -> (index or None, per-candidate stats). Main object off the border and 3-60 %
    of the frame. Preferred: a single sizeable component ("single"); else one dominant component whose extras are
    < --dominant of its size ("dominant": the extras, e.g. a brush or crumbs, are cut away). Largest area wins."""
    import numpy as np
    stats = []
    for i, c in enumerate(cands):
        n, border, area, _, second = score_alpha(np.asarray(c)[..., 3] / 255.0, min_part)
        fits = not border and 0.03 <= area <= 0.6
        stats.append({"k": i, "n_parts": n, "border": border, "area": area, "second": second,
                      "single": fits and n == 1, "dominant": fits and second < dominant})
    for key in ("single", "dominant"):
        ok = [s for s in stats if s[key]]
        if ok:
            return max(ok, key=lambda s: s["area"])["k"], stats
    return None, stats


def keep_main(img, min_part):
    """RGBA PIL -> same with alpha zeroed outside the largest component (soft edges kept inside a grown mask)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    a = np.asarray(img).copy()
    main = score_alpha(a[..., 3] / 255.0, min_part)[3]
    grown = ndimage.binary_dilation(main, iterations=4)
    a[..., 3] = np.where(grown, a[..., 3], 0)
    return Image.fromarray(a)


def mesh_parts(glb_path, min_part):
    """Connected pieces of the exported mesh holding >= min_part of the largest piece's surface area.

    Vertices are merged by position first (the GLB splits them along UV seams), and pieces are counted from face
    adjacency: trimesh's split() on the raw GLB built one mesh per UV chart and got pods OOM-killed.
    """
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.csgraph  # noqa: F401
    import trimesh
    m = trimesh.load(glb_path, force="mesh", process=False)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    _, inv = np.unique(np.round(v / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    f = inv.reshape(-1)[f]
    nv = int(f.max()) + 1
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
    _, lab = sp.csgraph.connected_components(g, directed=False)
    area = np.linalg.norm(np.cross(v[m.faces[:, 1]] - v[m.faces[:, 0]], v[m.faces[:, 2]] - v[m.faces[:, 0]]), axis=1)
    areas = np.bincount(lab[f[:, 0]], weights=area)
    areas = areas[areas > 0]
    return int((areas >= min_part * areas.max()).sum())


def export_guarded(src, dst, remesh, max_gb, timeout):
    """run trellis_export.py in a child; kill it above max_gb resident memory or after timeout. Returns "" if ok."""
    import subprocess
    import psutil
    p = subprocess.Popen([sys.executable, str(Path(__file__).with_name("trellis_export.py")), str(src), str(dst),
                          str(int(remesh))], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    proc, t0, peak, lines = psutil.Process(p.pid), time.time(), 0.0, []
    import threading
    th = threading.Thread(target=lambda: lines.extend(p.stdout), daemon=True)
    th.start()
    why = ""
    while p.poll() is None:
        try:
            peak = max(peak, proc.memory_info().rss / 2 ** 30)
        except psutil.Error:
            pass
        if peak > max_gb or time.time() - t0 > timeout:
            why = f"export killed: {peak:.0f} GB, {time.time() - t0:.0f}s"
            p.kill()
        time.sleep(0.5)
    th.join(5)
    steps = [x.strip() for x in lines if x.strip() and "%|" not in x][-3:]
    if not why and (p.returncode or not Path(dst).exists()):
        why = f"export exited {p.returncode}"
    if why:
        why += " after: " + " | ".join(steps)[-200:]
    print(f"  export peak {peak:.1f} GB {time.time() - t0:.0f}s {why}", flush=True)
    return why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", help="trellis_catalog.py CSV (default: the 20-object pilot list)")
    ap.add_argument("--trellis", required=True, help="TRELLIS.2 checkout")
    ap.add_argument("--pipeline", required=True, help="local TRELLIS.2-4B snapshot (pipeline.json edited)")
    ap.add_argument("--pipeline-type", default="1024_cascade")
    ap.add_argument("--candidates", type=int, default=4, help="SDXL images per object; the best single object wins")
    ap.add_argument("--min-part", type=float, default=0.15, help="a component / mesh piece counts if >= this x largest")
    ap.add_argument("--dominant", type=float, default=0.35,
                    help="fallback: accept a main component whose largest extra is < this x its size (extras cut)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--done", help="file of object names to skip (resume)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--remesh", type=int, default=0, help="o_voxel remesh in to_glb (1: TRELLIS' default; its "
                    "cumesh remesher took > 120 GB host memory on some objects and got pods killed)")
    ap.add_argument("--export-gb", type=float, default=60, help="kill a GLB export child above this RSS")
    ap.add_argument("--export-timeout", type=float, default=900)
    ap.add_argument("--max-faces", type=int, default=1000000, help="mesh cap before rendering / GLB post-processing "
                    "(TRELLIS' own example uses 16M; the CPU remesh of such meshes got pods OOM-killed)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    out = Path(a.out)
    for s in ("images", "cands", "glb", "views"):
        (out / s).mkdir(parents=True, exist_ok=True)
    if a.catalog:
        cat = pd.read_csv(a.catalog)
    else:
        cat = pd.DataFrame(PILOT, columns=["name", "group", "prompt", "size_m"])
    cat = cat.iloc[a.shard::a.n_shards]
    if a.done and Path(a.done).exists():
        done = set(Path(a.done).read_text().split())
        cat = cat[~cat.name.isin(done)]
    if a.limit:
        cat = cat.head(a.limit)
    print(f"shard {a.shard}/{a.n_shards}: {len(cat)} objects, {a.candidates} candidates each", flush=True)
    tag = f"{a.shard:02d}"

    # 1. text -> K candidate images per object (SDXL base); skipped where the candidates already exist
    todo = [r for r in cat.itertuples() if not (out / "cands" / f"{r.name}_{a.candidates - 1}.png").exists()]
    if todo:
        from diffusers import StableDiffusionXLPipeline
        sd = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0",
                                                       torch_dtype=torch.float16, variant="fp16",
                                                       use_safetensors=True).to("cuda")
        sd.set_progress_bar_config(disable=True)
        t0 = time.time()
        for j, r in enumerate(todo):
            g = torch.Generator("cuda").manual_seed(a.seed * 1000003 + zlib.crc32(r.name.encode()) % 100003)
            ims = sd([STYLE.format(p=r.prompt)] * a.candidates, negative_prompt=[NEG] * a.candidates,
                     num_inference_steps=30, guidance_scale=6.0, generator=g, width=1024, height=1024).images
            for k, im in enumerate(ims):
                im.save(out / "cands" / f"{r.name}_{k}.png")
            if (j + 1) % 10 == 0:
                print(f"images {j + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        del sd
        torch.cuda.empty_cache()

    # 2. pick a single-object candidate (BiRefNet), then image -> PBR asset (TRELLIS.2)
    sys.path.insert(0, a.trellis)
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.renderers import EnvMap
    from trellis2.utils import render_utils
    el = np.linspace(1, -1, 256)[:, None, None]  # simple studio environment: bright sky, grey floor
    sky = np.clip(0.35 + 0.9 * np.clip(el, 0, 1) ** 0.5, 0, None) * np.ones((256, 512, 3))
    sky[el[:, 0, 0] < 0] = 0.25
    env = EnvMap(torch.tensor(sky.astype(np.float32), device="cuda"))
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(a.pipeline)
    pipe.cuda()
    rembg = pipe.rembg_model
    # resume after a kill: keep earlier rows; an object that was in progress at two kills is skipped as "killed"
    pq = out / f"objects_{tag}.parquet"
    rows = pd.read_parquet(pq).to_dict("records") if pq.exists() else []
    seen = {x["name"] for x in rows}
    prog, kills = out / f"inprogress_{tag}.txt", out / f"kills_{tag}.txt"
    if prog.exists():
        nm = prog.read_text().strip()
        ks = (kills.read_text().split() if kills.exists() else []) + [nm]
        kills.write_text("\n".join(ks))
        if ks.count(nm) >= 2 and nm not in seen:
            rows.append({"name": nm, "status": "killed", "error": "process killed twice on this object"})
            seen.add(nm)
            pd.DataFrame(rows).to_parquet(pq)
    for r in cat.itertuples():
        if r.name in seen:
            continue
        prog.write_text(r.name)
        ts = time.time()
        row = {"name": r.name, "group": r.group, "prompt": r.prompt, "size_m": r.size_m}
        try:
            rembg.to("cuda")
            cands = [rembg(Image.open(out / "cands" / f"{r.name}_{k}.png").convert("RGB"))
                     for k in range(a.candidates)]
            rembg.cpu()
            k, stats = pick_candidate(cands, a.min_part, a.dominant)
            for s in stats:  # small jpg previews of every candidate, single-object ones marked
                im = Image.open(out / "cands" / f"{r.name}_{s['k']}.png").convert("RGB").resize((256, 256))
                im.save(out / "cands" / f"{r.name}_{s['k']}.jpg", quality=80)
            row.update({"n_single_cands": sum(s["single"] for s in stats),
                        "n_dominant_cands": sum(s["dominant"] for s in stats), "chosen": -1 if k is None else k,
                        "chosen_single": k is not None and stats[k]["single"]})
            if k is None:
                row.update({"status": "no_single_image", "error": ""})
            else:
                img = keep_main(cands[k], a.min_part)
                img.save(out / "images" / f"{r.name}.png")
                mesh = pipe.run(img, seed=a.seed, pipeline_type=a.pipeline_type, preprocess_image=True)[0]
                mesh.simplify(a.max_faces)
                res = render_utils.render_video(mesh, envmap=env, resolution=512, num_frames=8, r=2, fov=40,
                                                verbose=False)
                fr = render_utils.make_pbr_vis_frames(res, resolution=512)
                Image.fromarray(np.concatenate([fr[j][:512, :512] for j in (0, 2, 4, 6)], 1)).save(
                    out / "views" / f"{r.name}.jpg", quality=88)
                tmp = out / "glb" / f"{r.name}.pt"
                torch.save({"vertices": mesh.vertices.cpu(), "faces": mesh.faces.cpu(), "attrs": mesh.attrs.cpu(),
                            "coords": mesh.coords.cpu(), "layout": mesh.layout, "voxel_size": mesh.voxel_size}, tmp)
                del mesh, res, fr
                gc.collect()
                torch.cuda.empty_cache()
                why = export_guarded(tmp, out / "glb" / f"{r.name}.glb", a.remesh, a.export_gb, a.export_timeout)
                tmp.unlink(missing_ok=True)
                if why:
                    raise RuntimeError(why)
                n = mesh_parts(out / "glb" / f"{r.name}.glb", a.min_part)
                row.update({"status": "ok" if n == 1 else "multi_part", "mesh_parts": n, "error": ""})
        except Exception as e:  # noqa: BLE001 - one bad object must not stop the shard
            row.update({"status": "error", "error": repr(e)[:300]})
            torch.cuda.empty_cache()
        row["seconds"] = time.time() - ts
        rows.append(row)
        print(f"{r.name}: {row['status']} ({row.get('n_single_cands', '?')}/{a.candidates} single) "
              f"{row['seconds']:.0f}s", flush=True)
        pd.DataFrame(rows).to_parquet(pq)
        gc.collect()
        torch.cuda.empty_cache()
    prog.unlink(missing_ok=True)
    df = pd.DataFrame(rows)
    print(df.status.value_counts().to_string(), flush=True)

    # 3. contact sheet: chosen image | four PBR views (rows with a view only)
    lines = []
    for r in df[df.status.isin(["ok", "multi_part"])].itertuples():
        if not (out / "images" / f"{r.name}.png").exists() or not (out / "views" / f"{r.name}.jpg").exists():
            continue  # built by an earlier pod (resume): its files are on S3, not here
        im = np.asarray(Image.open(out / "images" / f"{r.name}.png").convert("RGB").resize((256, 256)))
        vv = np.asarray(Image.open(out / "views" / f"{r.name}.jpg").convert("RGB"))
        vv = cv2.resize(vv, (vv.shape[1] * 256 // vv.shape[0], 256))
        line = np.concatenate([im, vv], 1)
        cv2.putText(line, f"{r.name} [{r.status}]", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        lines.append(line)
    if lines:
        Image.fromarray(np.concatenate(lines, 0)).save(out / f"sheet_{tag}.jpg", quality=85)


if __name__ == "__main__":
    main()
