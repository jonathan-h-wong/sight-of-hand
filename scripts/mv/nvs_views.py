"""Novel-view test-time augmentation, part 1: generate small-orbit views of camera A's crop and check them against GT.

Frames, main camera A, fused cube and mattes as mv_depth_test (DexYCB s0 test, 80 frames, one per sequence first).
Per frame and input variant (fused = hand + object matte; hand / obj = that part's modal matte only), a novel-view
model renders the 8 orbit views of nvs_common.OFFSETS (+-5 and +-10 deg about the cube centre, same intrinsics), with
the cameras given exactly. Checks per generated view:

  reprojection: dense matches input <-> generated view (EfficientLoFTR). For a match whose input pixel lies on the GT
    hand / object surface (GT front depth at that pixel), the GT says where it must land in the generated view
    (project the GT surface point with the target camera); error = |matched - expected| px at 576 px. Also the
    "no-motion" error |input pixel - expected| (what a model that ignores the camera would score).
  silhouette IoU: GT projection of the part(s) into the target camera vs the generated foreground (white background).

Saves the generated views (gen_<frame>_<variant>.npz: images, masks, Blender c2w) for nvs_recon.py, rows.csv, a
summary and figures (vis/). Backends: seva (Stable Virtual Camera, diffusion) and lager (LagerNVS, feed-forward).

    python nvs_views.py --backend seva --shards DIR --index index.parquet --lcd-gt gt.npz --mano-obj MANO_UV_right.obj \
        --n 80 --out OUT [--calib 6 --scales 1,2,3]
"""
import argparse
import glob
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mv_depth_test as M  # noqa: E402
import nvs_common as NC  # noqa: E402

NG = 576  # generated view size


# ----------------------------------------------------------------------------------------------------------- backends
class Seva:
    """Stable Virtual Camera (img2img, 1 input + targets, cameras given). World recentred at the input camera and
    scaled by camera_scale (our world unit = the crop distance, so camera_scale = the object distance in SEVA units;
    its training normalization puts orbit-capture objects near 2)."""
    name = "seva"

    def __init__(self, a):
        import torch
        import diffusers
        orig = diffusers.AutoencoderKL.from_pretrained.__func__
        mirror = {"stabilityai/stable-diffusion-2-1-base": "sd2-community/stable-diffusion-2-1-base"}  # removed repo
        diffusers.AutoencoderKL.from_pretrained = classmethod(lambda cls, n, *x, **k: orig(cls, mirror.get(n, n), *x, **k))
        import seva.eval as SE
        from seva.model import SGMWrapper
        from seva.modules.autoencoder import AutoEncoder
        from seva.modules.conditioner import CLIPConditioner
        from seva.sampling import DiscreteDenoiser
        from seva.utils import load_model
        gvd = SE.get_value_dict

        def get_value_dict(curr_imgs, curr_input_frame_indices, curr_c2ws, curr_Ks, curr_input_camera_indices,
                           all_c2ws, camera_scale):  # centre on the input camera: translation scale = camera_scale
            i0 = curr_input_frame_indices[0]
            return gvd(curr_imgs, curr_input_frame_indices, curr_c2ws, curr_Ks, curr_input_camera_indices,
                       all_c2ws=curr_c2ws[i0:i0 + 1].clone(), camera_scale=camera_scale)
        SE.get_value_dict = get_value_dict
        self.SE, self.torch = SE, torch
        self.model = SGMWrapper(load_model(model_version=1.1, pretrained_model_name_or_path=a.weights,  # local dir
                                           weight_name="modelv1.1.safetensors", device="cpu", verbose=False).eval()).to("cuda")
        self.ae = AutoEncoder(chunk_size=1).to("cuda")
        self.cond = CLIPConditioner().to("cuda")
        self.den = DiscreteDenoiser(num_idx=1000, device="cuda")
        self.scale = a.camera_scale
        self.cfg, self.steps = a.cfg, a.steps

    def __call__(self, rgb, K, T_in, T_out, seed=0):
        torch = self.torch
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "in.png")
            Image.fromarray(rgb).save(p)
            c2w = np.stack([T_in] + list(T_out)) @ np.diag([1.0, -1.0, -1.0, 1.0])  # Blender -> OpenCV axes
            n = len(c2w)
            vd = {"H": NG, "W": NG, "T": 21, "C": 4, "f": 8,
                  "options": {"chunk_strategy": "nearest-gt", "video_save_fps": 2.0, "beta_linear_start": 5e-6,
                              "log_snr_shift": 2.4, "guider_types": 1, "cfg": self.cfg, "camera_scale": self.scale,
                              "num_steps": self.steps, "cfg_min": 1.2, "encoding_t": 1, "decoding_t": 1,
                              "save_input": False}}
            gen = self.SE.run_one_scene("img2img", vd, model=self.model, ae=self.ae, conditioner=self.cond,
                                        denoiser=self.den,
                                        image_cond={"img": [p] + [None] * (n - 1), "input_indices": [0],
                                                    "prior_indices": None},
                                        camera_cond={"c2w": torch.tensor(c2w[:, :3]).float(),
                                                     "K": torch.tensor(np.stack([K] * n)).float(),
                                                     "input_indices": list(range(n))},
                                        save_path=os.path.join(d, "out"), use_traj_prior=False, traj_prior_Ks=None,
                                        traj_prior_c2ws=None, seed=seed)
            for _ in gen:
                pass
            fs = sorted(glob.glob(os.path.join(d, "out", "samples-rgb", "*.png")))
            if len(fs) != n - 1:
                raise RuntimeError(f"seva wrote {len(fs)} views, expected {n - 1}")
            return [np.array(Image.open(f).convert("RGB").resize((NG, NG), Image.BICUBIC)) for f in fs]


class Lager:
    """LagerNVS general 512 (feed-forward, real time), posed single-view mode: the input camera at the origin with its
    true intrinsics (cond rays and camera token kept, as in posed training), targets as Plucker rays. Single-view
    scenes use world-based normalization, so the target translations are in the model's own unit: camera_scale =
    the object distance in that unit (picked on calibration frames, as for SEVA). Runs at 512 px."""
    name = "lager"
    NL = 512

    def __init__(self, a):
        import torch
        sys.path.insert(0, a.lager_root)
        from huggingface_hub import hf_hub_download
        from models.encoder_decoder import EncDec_VitB8
        from data.normalization import build_cam_cond
        from vggt.utils.load_fn import load_and_preprocess_images
        self.torch, self.build_cam_cond, self.load = torch, build_cam_cond, load_and_preprocess_images
        m = EncDec_VitB8(pretrained_vggt=False, attention_to_features_type="bidirectional_cross_attention")
        wp = os.path.join(a.weights, "model.pt") if a.weights else hf_hub_download("facebook/lagernvs_general_512",
                                                                                     filename="model.pt")
        m.load_state_dict(torch.load(wp, map_location="cpu")["model"])
        self.model = m.cuda().eval()
        self.scale = a.camera_scale

    def __call__(self, rgb, K, T_in, T_out, seed=0):
        torch, NL = self.torch, self.NL
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "in.png")
            Image.fromarray(rgb).resize((NL, NL), Image.BICUBIC).save(p)
            img = self.load([p], mode="resize", target_size=NL, patch_size=8).cuda()  # (1, 3, NL, NL) in [0, 1]
        assert tuple(img.shape[-2:]) == (NL, NL), img.shape
        fl = np.diag([1.0, -1.0, -1.0, 1.0])
        c2w = np.stack([T_in] + list(T_out)) @ fl  # OpenCV axes
        c2w = np.linalg.inv(c2w[0])[None] @ c2w   # input camera at the origin
        c2w[:, :3, 3] *= self.scale              # world unit = crop distance -> model unit
        k = K * NL / NG
        fx = torch.tensor([[k[0, 0], k[1, 1], k[0, 2], k[1, 2]]] * len(c2w), dtype=torch.float32)
        enc, tok = self.build_cam_cond(torch.tensor(c2w, dtype=torch.float32), fx, 1, (NL, NL), 0.0, 0.0, "test")
        V = len(c2w)
        imgs = torch.cat([img[None], torch.zeros(1, V - 1, 3, NL, NL, device="cuda")], 1)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = self.model(imgs, enc[None].cuda(), tok[None].cuda(), num_cond_views=1)
        o = out[0, 1:, :3].float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        return [np.array(Image.fromarray((x * 255).round().astype(np.uint8)).resize((NG, NG), Image.BICUBIC)) for x in o]


BACKENDS = {"seva": Seva, "lager": Lager}


# ---------------------------------------------------------------------------------------------------------- matching
class Matcher:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForKeypointMatching
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained("zju-community/efficientloftr")
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForKeypointMatching.from_pretrained("zju-community/efficientloftr").to(self.dev).eval()

    def __call__(self, im0, im1, thr=0.2):
        a, b = Image.fromarray(im0), Image.fromarray(im1)
        x = self.proc([[a, b]], return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            o = self.model(**x)
        r = self.proc.post_process_keypoint_matching(o, [[(a.height, a.width), (b.height, b.width)]], threshold=thr)[0]
        return r["keypoints0"].cpu().numpy(), r["keypoints1"].cpu().numpy(), r["matching_scores"].cpu().numpy()


class FlowMatcher:
    """Dense RAFT flow (torchvision raft_large) from the input to a generated view, sampled on a pixel grid of the
    input's foreground; points failing a forward-backward check (occluded / unreliable) are dropped. Sub-pixel, unlike
    EfficientLoFTR, which snaps to its 8 px coarse grid and so cannot see shifts of a few pixels."""

    def __init__(self, stride=3, fb_tol=1.5, iters=12):
        import torch
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        self.torch, self.stride, self.fb_tol, self.iters = torch, stride, fb_tol, iters
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(self.dev).eval()

    def _t(self, a):
        return (self.torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float() / 127.5 - 1).to(self.dev)

    def __call__(self, im0, im1, thr=None):
        torch = self.torch
        H, W = im0.shape[:2]
        with torch.no_grad():
            a, b = self._t(im0), self._t(im1)
            f = self.net(torch.cat([a, b]), torch.cat([b, a]), num_flow_updates=self.iters)[-1].cpu().numpy()
        fw, bw = f[0], f[1]
        fg = im0.astype(int).sum(-1) < 735          # non-white input pixels (backgrounds are composited on white)
        v, u = np.mgrid[0:H:self.stride, 0:W:self.stride]
        u, v = u.ravel(), v.ravel()
        ok = fg[v, u]
        u, v = u[ok], v[ok]
        k0 = np.stack([u, v], 1).astype(np.float64)
        k1 = k0 + fw[:, v, u].T
        uu, vv = np.clip(np.round(k1[:, 0]).astype(int), 0, W - 1), np.clip(np.round(k1[:, 1]).astype(int), 0, H - 1)
        back = k1 + bw[:, vv, uu].T
        fb = np.linalg.norm(back - k0, axis=1)
        inb = (k1[:, 0] >= 0) & (k1[:, 0] < W) & (k1[:, 1] >= 0) & (k1[:, 1] < H)
        keep = (fb < self.fb_tol) & inb
        return k0[keep], k1[keep], 1.0 / (1.0 + fb[keep])


def front_points(P, part, gA, TA, cax):
    """Per pixel of camera A's NG-px crop: index of the nearest GT surface sample (-1 none) and its part."""
    uv, z = NC.project(P, gA, TA, cax, NG)
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < NG) & (v >= 0) & (v < NG) & (z > 0)
    idx = np.full(NG * NG, -1)
    i = v[ok] * NG + u[ok]
    o = np.argsort(-z[ok])
    idx[i[o]] = np.flatnonzero(ok)[o]
    idx = idx.reshape(NG, NG)
    return idx, np.where(idx >= 0, part[np.maximum(idx, 0)], 0)


def reproj(match, rgb_in, gens, Ts, P, part, gA, TA, cax, lab_in, want):
    """Per generated view: reprojection errors of matches on the wanted part(s) (want: set of part ids)."""
    idx, pt = front_points(P, part, gA, TA, cax)
    res = []
    for g, T in zip(gens, Ts):
        k0, k1, sc = match(rgb_in, g)
        u0, v0 = np.clip(np.round(k0[:, 0]).astype(int), 0, NG - 1), np.clip(np.round(k0[:, 1]).astype(int), 0, NG - 1)
        ii = idx[v0, u0]
        keep = (ii >= 0) & np.isin(pt[v0, u0], list(want)) & np.isin(lab_in[v0, u0], list(want))
        exp, _ = NC.project(P[ii[keep]], gA, T, cax, NG)
        e = np.linalg.norm(k1[keep] - exp, axis=1)
        e0 = np.linalg.norm(k0[keep] - exp, axis=1)
        res.append(dict(k0=k0[keep], k1=k1[keep], exp=exp, err=e, err0=e0, part=pt[v0, u0][keep], n_all=len(k0)))
    return res


def parallax(r, n_min=5):
    """Relative hand-object motion, the depth signal, for one generated view. True relative motion m = median
    expected displacement (exp - input pixel) of hand matches minus that of object matches; predicted p = the same
    with the matched location. gain = p.m / |m|^2 (1: the right parallax, 0: hand and object move together),
    par_err = |p - m| px, par_true = |m| px; err_rel = median match error after removing the view's median shift
    (a global shift is a scale / pivot mismatch, not relative geometry). glob_gain / glob_cos: the overall shift's
    size and direction against the true one; flow_gain / flow_r2: per-pixel motion beyond the shift."""
    out = dict(gain=np.nan, par_err=np.nan, par_true=np.nan, err_rel=np.nan, glob_gain=np.nan, glob_cos=np.nan,
               flow_gain=np.nan, flow_r2=np.nan)
    if len(r["err"]) >= n_min:
        d = r["k1"] - r["exp"]
        out["err_rel"] = float(np.median(np.linalg.norm(d - np.median(d, 0), axis=1)))
        t, q = r["exp"] - r["k0"], r["k1"] - r["k0"]
        mt, mq = np.median(t, 0), np.median(q, 0)
        if np.linalg.norm(mt) > 0.5:  # the view's overall shift: the right direction and size? (1, 1 = yes)
            out["glob_gain"] = float(mq @ mt / (mt @ mt))
            out["glob_cos"] = float(mq @ mt / (np.linalg.norm(mq) * np.linalg.norm(mt) + 1e-9))
        # every pixel's motion beyond the shift: slope of predicted on true, and the share of true motion explained
        tc, qc = t - mt, q - mq
        if (tc * tc).sum() > 0:
            out["flow_gain"] = float((qc * tc).sum() / (tc * tc).sum())
            out["flow_r2"] = float(1 - ((qc - tc) ** 2).sum() / (tc * tc).sum())
    h, o = r["part"] == 1, r["part"] == 2
    if h.sum() < n_min or o.sum() < n_min:
        return out
    true_ = r["exp"] - r["k0"]
    pred_ = r["k1"] - r["k0"]
    m = np.median(true_[h], 0) - np.median(true_[o], 0)
    p = np.median(pred_[h], 0) - np.median(pred_[o], 0)
    out.update(par_err=float(np.linalg.norm(p - m)), par_true=float(np.linalg.norm(m)))
    if np.linalg.norm(m) > 0.5:
        out["gain"] = float(p @ m / (m @ m))
    return out


# -------------------------------------------------------------------------------------------------------- figures
def contour(m):
    import cv2
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cs


def draw_strip(rgb_in, gens, gt_masks, gen_masks, offs, path, tile=224):
    import cv2
    tiles = []
    for j, (im, gm, mm) in enumerate([(rgb_in, gt_masks[0], None)] + list(zip(gens, gt_masks[1:], gen_masks))):
        x = im.copy()
        cv2.drawContours(x, contour(gm), -1, (0, 200, 0), 2)
        if mm is not None:
            cv2.drawContours(x, contour(mm), -1, (230, 0, 0), 2)
        x = np.array(Image.fromarray(x).resize((tile, tile), Image.BILINEAR))
        lbl = "input A" if j == 0 else f"az {offs[j - 1][0]:+d} el {offs[j - 1][1]:+d}"
        cv2.putText(x, lbl, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(x, lbl, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(x)
    Image.fromarray(np.concatenate(tiles, 1)).save(path)


def draw_matches(g, r, path, n=120):
    """Generated view; green = where the GT says the input pixel must land, red = where the match put it."""
    im = Image.fromarray(g.copy())
    d = ImageDraw.Draw(im)
    sel = np.random.default_rng(0).permutation(len(r["err"]))[:n]
    for i in sel:
        (x1, y1), (x2, y2) = r["exp"][i], r["k1"][i]
        d.line([x1, y1, x2, y2], fill=(255, 230, 0), width=1)
        d.ellipse([x1 - 2, y1 - 2, x1 + 2, y1 + 2], fill=(0, 220, 0))
        d.ellipse([x2 - 2, y2 - 2, x2 + 2, y2 + 2], fill=(230, 0, 0))
    if len(r["err"]):
        d.text((6, 6), f"median err {np.median(r['err']):.1f}px  (no-motion {np.median(r['err0']):.1f}px)",
               fill=(0, 0, 0))
    im.save(path)


# ------------------------------------------------------------------------------------------------------------- main
def frame_setup(vs, gt, HF):
    import trimesh
    A, gA, HA, OA, c, views, _ = M.build_views(vs, gt, 60.0)
    Hs = np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(HA, HF, process=False), 30000, seed=0)[0])
    P = np.concatenate([Hs, OA])
    part = np.r_[np.ones(len(Hs), np.int8), np.full(len(OA), 2, np.int8)]
    vA = views[0]
    import cv2
    labA = M.C.crop_image(vs[A]["lab"], vs[A]["K"], gA, order=0)
    lab576 = cv2.resize(labA.astype(np.uint8), (NG, NG), interpolation=cv2.INTER_NEAREST)
    return dict(A=A, gA=gA, P=P, part=part, TA=vA["T"], cax=vA["cax"], rgba=vA["rgba"], labA=labA, lab576=lab576)


def run_frame(gen, match, f, variant, offs, seed=0, signs=(1, 1)):
    """signs: (az, el) multipliers applied to the cameras given to the model only (convention diagnostics); the
    metrics always use the true cameras."""
    want = {"fused": {1, 2}, "hand": {1}, "obj": {2}}[variant]
    rgba = f["rgba"] if variant == "fused" else NC.part_rgba(f["rgba"], f["labA"], min(want))
    rgb = np.array(Image.fromarray(NC.on_white(rgba)).resize((NG, NG), Image.BICUBIC))
    fpx = NG / 2 / math.tan(f["cax"] / 2)
    K = np.array([[fpx, 0, NG / 2], [0, fpx, NG / 2], [0, 0, 1.0]])
    Ts = [NC.orbit_c2w(f["TA"], az, el) for az, el in offs]
    Tm = Ts if signs == (1, 1) else [NC.orbit_c2w(f["TA"], signs[0] * az, signs[1] * el) for az, el in offs]
    t0 = time.time()
    gens = gen(rgb, K, f["TA"], Tm, seed=seed)
    dt = time.time() - t0
    sel = np.isin(f["part"], list(want))
    gt_masks = [NC.splat_mask(NC.project(f["P"][sel], f["gA"], T, f["cax"], NG)[0], NG) for T in [f["TA"]] + Ts]
    idx, _ = front_points(f["P"], f["part"], f["gA"], f["TA"], f["cax"])  # the surface camera A sees (and the matte)
    vis = np.zeros(len(f["P"]), bool)
    ii = idx[(idx >= 0) & np.isin(f["lab576"], list(want))]
    vis[ii] = True
    vis_masks = [NC.splat_mask(NC.project(f["P"][vis & sel], f["gA"], T, f["cax"], NG)[0], NG, rad=4) for T in Ts]
    gen_masks = [NC.white_mask(g) for g in gens]
    rp = reproj(match, rgb, gens, Ts, f["P"], f["part"], f["gA"], f["TA"], f["cax"], f["lab576"], want)
    return rgb, gens, Ts, gt_masks, gen_masks, rp, dt, vis_masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="seva", choices=sorted(BACKENDS))
    ap.add_argument("--shards", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--lcd-gt", required=True)
    ap.add_argument("--mano-obj", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--variants", default="fused,hand,obj")
    ap.add_argument("--camera-scale", type=float, default=2.0)
    ap.add_argument("--weights", default="", help="local dir with the backend's checkpoint (seva: "
                    "modelv1.1.safetensors, lager: model.pt); pods get the gated weights from S3, not the Hub")
    ap.add_argument("--lager-root", default="/workspace/lagernvs", help="LagerNVS checkout (lager backend)")
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--calib", type=int, default=0, help="> 0: first pick camera_scale on this many frames that are "
                    "NOT in the n test frames (fused variant, median reprojection error), from --scales")
    ap.add_argument("--scales", default="1,2,3")
    ap.add_argument("--diag", default="", help="comma list of scale:az_sign:el_sign configurations to score on the "
                    "first n frames (fused) instead of the full run")
    ap.add_argument("--n-vis", type=int, default=12)
    ap.add_argument("--rescore", default="", help="dir of saved gen_<fi>_<variant>.npz: recompute the metrics only")
    ap.add_argument("--matcher", default="flow", choices=["flow", "loftr"], help="flow: dense RAFT (sub-pixel); loftr: EfficientLoFTR (8 px grid)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    (out / "gen").mkdir(exist_ok=True)
    idx = pd.read_parquet(a.index)
    sel, pick = M.pick_frames(idx, a.n + a.calib)
    calib, pick = pick[a.n:], pick[:a.n]  # calibration frames come after the test frames: never the same frames
    tars = sorted(glob.glob(f"{a.shards}/test_*.tar"))
    data = M.load_frame_views(tars, list(sel.key))
    gt = np.load(a.lcd_gt, allow_pickle=True)
    HF = M.mano_faces(a.mano_obj)
    if a.rescore:  # metrics only, from the saved views of an earlier run (same frames, same cameras)
        class Saved:
            scale = None
            def __init__(self):
                self.cur = None
            def __call__(self, rgb, K, T_in, T_out, seed=0):
                z = np.load(self.cur)
                assert np.allclose(z["c2w"], np.stack(T_out), atol=1e-6), "saved views were made for other cameras"
                return list(z["imgs"])
        gen = Saved()
    else:
        gen = BACKENDS[a.backend](a)
    match = FlowMatcher() if a.matcher == "flow" else Matcher()
    offs = NC.OFFSETS

    def frames(pk):
        for fi, (seq, frame) in enumerate(pk):
            d = sel[(sel.seq == seq) & (sel.frame == frame)]
            vs = {r.serial: data[r.key] for r in d.itertuples() if r.key in data and "img" in data[r.key]}
            if len(vs) >= 4:
                yield fi, seq, frame, frame_setup(vs, gt, HF)

    if a.diag:  # convention / scale diagnostics on the first n frames (fused): one summary line per configuration
        dg = []
        for cfg in a.diag.split(","):
            sc, sa, se = cfg.split(":")
            gen.scale = float(sc)
            for fi, seq, frame, f in frames(pick):
                *_, rp, dt, _ = run_frame(gen, match, f, "fused", offs, signs=(int(sa), int(se)))
                for (az, el), r in zip(offs, rp):
                    dg.append(dict(cfg=cfg, fi=fi, az=az, el=el, err=float(np.median(r["err"])) if len(r["err"]) >= 5 else np.nan,
                                   err0=float(np.median(r["err0"])) if len(r["err0"]) >= 5 else np.nan, **parallax(r)))
            d_ = pd.DataFrame(dg)
            d_ = d_[d_.cfg == cfg]
            print(f"[diag] {cfg}: az views {d_[d_.el == 0].err.median():.2f}px (no-motion {d_[d_.el == 0].err0.median():.2f}), "
                  f"el views {d_[d_.az == 0].err.median():.2f}px (no-motion {d_[d_.az == 0].err0.median():.2f}); shift gain "
                  f"{d_.glob_gain.median():.2f} cos {d_.glob_cos.median():.2f}, flow gain {d_.flow_gain.median():.2f} "
                  f"R2 {d_.flow_r2.median():.2f}, hand-object gain {d_.gain.median():.2f}", flush=True)
        pd.DataFrame(dg).to_csv(out / "diag.csv", index=False)
        return

    if a.calib and not a.rescore and hasattr(gen, "scale"):
        cal = []
        for s in [float(x) for x in a.scales.split(",")]:
            gen.scale = s
            for fi, seq, frame, f in frames(calib):
                *_, rp, dt, _ = run_frame(gen, match, f, "fused", offs)
                e = np.concatenate([r["err"] for r in rp])
                cal.append(dict(scale=s, seq=seq, frame=frame, med=float(np.median(e)) if len(e) else np.nan))
                print(f"[calib] scale {s} {seq}/{frame}: median reprojection {cal[-1]['med']:.2f}px", flush=True)
        cdf = pd.DataFrame(cal)
        cdf.to_csv(out / "calib.csv", index=False)
        best = float(cdf.groupby("scale").med.median().idxmin())
        print(f"[calib] per-scale median: {cdf.groupby('scale').med.median().round(2).to_dict()} -> {best}", flush=True)
        gen.scale = best

    rows, t0 = [], time.time()
    for fi, seq, frame, f in frames(pick):
        for variant in a.variants.split(","):
            if a.rescore:
                gen.cur = Path(a.rescore) / f"gen_{fi:03d}_{variant}.npz"
                if not gen.cur.exists():
                    continue
            rgb, gens, Ts, gtm, gm, rp, dt, vm = run_frame(gen, match, f, variant, offs)
            if not a.rescore:
                np.savez_compressed(out / "gen" / f"gen_{fi:03d}_{variant}.npz", imgs=np.stack(gens),
                                    masks=np.stack(gm), c2w=np.stack(Ts), offs=np.array(offs), seq=seq, frame=frame,
                                    cax=f["cax"], input=rgb)
            for j, ((az, el), r) in enumerate(zip(offs, rp)):
                row = dict(fi=fi, seq=seq, frame=frame, variant=variant, az=az, el=el, ang=math.hypot(az, el),
                           sec=dt, n_match=len(r["err"]), n_all=r["n_all"], sil_iou=NC.iou(gtm[j + 1], gm[j]),
                           sil_iou_vis=NC.iou(vm[j], gm[j]), **parallax(r))
                for nm, k in (("all", None), ("hand", 1), ("obj", 2)):
                    m = np.ones(len(r["err"]), bool) if k is None else r["part"] == k
                    row[f"err_{nm}"] = float(np.median(r["err"][m])) if m.sum() >= 5 else np.nan
                    row[f"err0_{nm}"] = float(np.median(r["err0"][m])) if m.sum() >= 5 else np.nan
                    row[f"err90_{nm}"] = float(np.quantile(r["err"][m], 0.9)) if m.sum() >= 5 else np.nan
                rows.append(row)
            if fi < a.n_vis:
                draw_strip(rgb, gens, gtm, gm, offs, out / "vis" / f"strip_{fi:03d}_{variant}.png")
                if variant == "fused":
                    for j in (4, 6):  # az +10, el +10
                        draw_matches(gens[j], rp[j], out / "vis" / f"match_{fi:03d}_v{j}.png")
                    np.save(out / "vis" / f"errs_{fi:03d}.npy", np.concatenate([r["err"] for r in rp]))
            print(f"[{fi + 1}/{len(pick)}] {variant}: {dt:.1f}s, median err {np.nanmedian([r_['err_all'] for r_ in rows[-8:]]):.2f}px "
                  f"(no-motion {np.nanmedian([r_['err0_all'] for r_ in rows[-8:]]):.2f}), sil IoU "
                  f"{np.nanmean([r_['sil_iou'] for r_ in rows[-8:]]):.3f}  {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows.csv", index=False)
    s = df.groupby(["variant", "ang"])[["err_all", "err0_all", "err_rel", "err_hand", "err_obj", "err90_all", "gain", "glob_gain", "glob_cos", "flow_gain", "flow_r2",
                                        "par_err", "par_true", "sil_iou", "sil_iou_vis", "n_match"]].median()
    s["sec_per_call"] = df.groupby(["variant", "ang"]).sec.median()
    print(s.round(3).to_string(), flush=True)
    json.dump({"backend": a.backend, "camera_scale": getattr(gen, "scale", None),
               "table": {f"{k[0]}@{k[1]:.1f}": v for k, v in s.round(4).to_dict("index").items()}},
              open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
