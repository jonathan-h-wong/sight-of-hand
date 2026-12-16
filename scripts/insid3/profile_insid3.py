"""INSID3 per-frame cost, stage by stage, and a streaming-style path with the same output (GPU; runs on CPU too).

Two paths over the box-test queries (prep_box_test.py data), both classes per frame (hand, grasped object):

  stock   what box_test.py runs: per class, the k references and the target are encoded together, the target's
          patches are clustered, and cluster statistics are computed in Python loops (INSID3 at the pinned commit).
  fast    per class, the references are encoded once and kept with their debiased features, downsampled masks and
          prototype; per frame the target is encoded once, clustered once (the clustering depends only on the target,
          not on the class), and cluster prototypes / mean similarities are scatter sums instead of loops.

The two paths run the same operations in the same order, so the masks should agree up to bf16 batch effects; parity is
reported as mask IoU (fast vs stock) per class. The stock path here re-implements INSID3.predict_mask with timers;
--check-stock also times the library's own segment() so the re-implementation can be checked against it.

Stages (ms per frame, both classes; synchronised): encode, debias, match (prototype + forward/backward matching),
cluster_dist (patch similarity matrix and its copy to the CPU), cluster_fit (sklearn average linkage), aggregate
(prototypes, seed selection, merging), finalize (upsampling to the frame). Both paths are also scored by box IoU of
the largest component against the GT modal box (as box_test.py's 'cc' rule). Also: one ViT-L forward on a 512 crop,
the backbone cost of the prompted amodal head.

    python profile_insid3.py --data <prep data> --insid3 <repo> --dinov3 <repo> --weights <pth> \\
        --sizes 512,1024 --shots 1,5 --n 60 --out out/
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from box_test import box_iou, box_of, largest_cc


class Timer:
    def __init__(self, device):
        self.cuda = device == "cuda"
        self.t = {}

    def sync(self):
        if self.cuda:
            import torch
            torch.cuda.synchronize()

    def start(self):
        self.sync()
        self._t0 = time.perf_counter()

    def lap(self, name):
        self.sync()
        t1 = time.perf_counter()
        self.t[name] = self.t.get(name, 0.0) + (t1 - self._t0) * 1000
        self._t0 = t1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--insid3", required=True)
    ap.add_argument("--dinov3", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sizes", default="512,1024")
    ap.add_argument("--shots", default="1,5")
    ap.add_argument("--n", type=int, default=60, help="query frames per setting (after warm-up)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--check-stock", type=int, default=5, help="frames on which the library's segment() is also timed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    sys.path.insert(0, a.insid3)
    from models.insid3 import INSID3
    from utils.clustering import agglomerative_clustering, compute_cluster_prototypes
    from utils.data import downsample_mask, load_image, load_mask
    torch.set_grad_enabled(False)

    d, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    refs = pd.read_parquet(d / "refs.parquet")
    qs = pd.read_parquet(d / "queries.parquet")
    qs = qs.sample(frac=1.0, random_state=0).head(a.warmup + a.n)  # a mix of objects, fixed
    enc = torch.hub.load(a.dinov3, "dinov3_vitl16", source="local", weights=a.weights)
    dev = a.device
    gpu = torch.cuda.get_device_name() if dev == "cuda" else f"cpu x{torch.get_num_threads()}"
    print(f"device {gpu}; {len(qs)} queries ({a.warmup} warm-up)", flush=True)

    rows, parity = [], []
    for size in [int(s) for s in a.sizes.split(",")]:
        model = INSID3(encoder=enc, image_size=size, resize_to_orig_size=True, device=dev).to(dev).eval()
        for k in [int(s) for s in a.shots.split(",")]:
            ref_in = {}  # cls -> (images [S,3,H,W], masks [S,H,W]) as INSID3 loads them

            def ref_inputs(cls):
                if cls not in ref_in:
                    r = refs[refs.cls == cls].sort_values("shot").head(k)
                    part = "hand" if cls == "hand" else "obj"
                    ims = torch.cat([load_image(Image.open(d / "refs" / f"{key}.jpg").convert("RGB"),
                                                model._transform, dev)[0] for key in r.key])
                    ms = torch.cat([load_mask(Image.open(d / "refs" / f"{key}_{part}.png"), size, dev) for key in r.key])
                    ref_in[cls] = (ims, ms)
                return ref_in[cls]

            ref_cache = {}  # fast path: cls -> per-class reference state

            def ref_state(cls):
                if cls not in ref_cache:
                    ims, ms = ref_inputs(cls)
                    f = F.normalize(model._extract_features(ims.unsqueeze(0)), p=2, dim=2)  # [1,S,C,h,w]
                    fd = model._debias_features(f)[0]  # [S,C,h,w]
                    S, C, h, w = fd.shape
                    mds = [downsample_mask(ms[s:s + 1].unsqueeze(1), h, w) for s in range(S)]  # each [h,w] bool
                    protos = [fd[s][:, mds[s]].mean(1) for s in range(S) if mds[s].any()]
                    proto = F.normalize(torch.stack(protos).mean(0), p=2, dim=0).unsqueeze(1)  # [C,1]
                    ref_cache[cls] = {"fd": fd.reshape(S, C, h * w), "m": torch.stack(mds).reshape(S, h * w),
                                      "proto": proto}
                return ref_cache[cls]

            def stock_frame(img, classes, T):
                """INSID3.predict_mask per class, as box_test.py calls it, with timers."""
                masks = {}
                for cls in classes:
                    T.start()
                    ims, ms = ref_inputs(cls)
                    tgt, model._orig_tgt_size = load_image(img, model._transform, dev)
                    S = ims.shape[0]
                    fmaps = F.normalize(model._extract_features(torch.cat([ims, tgt]).unsqueeze(0)), p=2, dim=2)
                    T.lap("encode")
                    _, _, C, h, w = fmaps.shape
                    feat_tgt = fmaps[:, S]
                    deb = model._debias_features(fmaps)
                    T.lap("debias")
                    rm = ms.unsqueeze(1)
                    protos = []
                    for s in range(S):
                        fg = deb[0, s, :, downsample_mask(rm[s:s + 1], h, w)]
                        if fg.shape[1] > 0:
                            protos.append(fg.mean(dim=1))
                    proto = F.normalize(torch.stack(protos).mean(0), p=2, dim=0).unsqueeze(1)
                    sims = [torch.einsum("bchw,bcxy->bhwxy", deb[:, m], deb[:, S]) for m in range(S)]
                    cand = model._locate_candidates(sims, rm, deb[:, S], proto, h, w)
                    T.lap("match")
                    if cand.sum() == 0:
                        masks[cls] = model._finalize_mask(cand, tgt)
                        T.lap("finalize")
                        continue
                    X = feat_tgt[0].reshape(C, -1).permute(1, 0)
                    Sm = (X @ X.T).clamp(-1, 1)
                    D = (1.0 - Sm).cpu().numpy()
                    T.lap("cluster_dist")
                    from sklearn.cluster import AgglomerativeClustering
                    lab = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                                  distance_threshold=float(1.0 - model.tau)).fit_predict(D)
                    labels = torch.from_numpy(lab).long().to(dev).reshape(h, w)
                    T.lap("cluster_fit")
                    K = int(labels.max().item()) + 1
                    cp = compute_cluster_prototypes(deb[0, S].reshape(C, -1).permute(1, 0), labels.view(-1), K)
                    pm = model._seed_and_aggregate(cand, labels, cp, K, proto, feat_tgt, deb[:, S], h, w)
                    T.lap("aggregate")
                    masks[cls] = model._finalize_mask(pm, tgt)
                    T.lap("finalize")
                return masks

            def fast_frame(img, classes, T):
                T.start()
                states = {cls: ref_state(cls) for cls in classes}  # cached after the first frame of a class
                T.lap("ref_cache")
                tgt, model._orig_tgt_size = load_image(img, model._transform, dev)
                ft = F.normalize(model._extract_features(tgt.unsqueeze(0)), p=2, dim=2)  # [1,1,C,h,w]
                T.lap("encode")
                _, _, C, h, w = ft.shape
                N = h * w
                X = ft[0, 0].reshape(C, N)  # original space [C,N]
                Xd = model._debias_features(ft)[0, 0].reshape(C, N)  # debiased [C,N]
                T.lap("debias")
                cands = {}
                for cls, st in states.items():
                    fwd = (st["proto"][:, 0] @ Xd)  # [N]
                    fm = fwd > 0
                    if fm.sum() == 0:
                        fm = fwd > float(torch.quantile(fwd, 0.9))
                    nn_idx = torch.einsum("scr,ct->str", st["fd"], Xd).argmax(dim=2)  # [S,N]: best ref patch per tgt
                    votes = torch.gather(st["m"].to(torch.int32), 1, nn_idx).sum(0)
                    cands[cls] = (fm & (votes >= math.ceil(st["fd"].shape[0] / 2)), fwd)
                T.lap("match")
                need = [c for c in classes if cands[c][0].any()]
                if need:
                    Xt = X.T.contiguous()
                    D = (1.0 - (Xt @ X).clamp(-1, 1)).cpu().numpy()
                    T.lap("cluster_dist")
                    from sklearn.cluster import AgglomerativeClustering
                    lab = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                                  distance_threshold=float(1.0 - model.tau)).fit_predict(D)
                    labels = torch.from_numpy(lab).long().to(dev)  # [N], 0..K-1, every label used
                    T.lap("cluster_fit")
                    K = int(labels.max().item()) + 1
                    cnt = torch.bincount(labels, minlength=K).to(X.dtype)
                    pd_ = F.normalize(torch.zeros(K, C, device=dev, dtype=X.dtype).index_add_(0, labels, Xd.T), dim=1)
                    po = F.normalize(torch.zeros(K, C, device=dev, dtype=X.dtype).index_add_(0, labels, X.T), dim=1)
                masks = {}
                for cls in classes:
                    cand, fwd = cands[cls]
                    if not cand.any():
                        masks[cls] = cand.reshape(h, w)
                        continue
                    mids, npx = labels[cand].unique(return_counts=True)
                    aw = torch.zeros(K, device=dev)
                    aw[mids] = npx.float() / cnt[mids]
                    proto = states[cls]["proto"][:, 0]
                    seed = int(mids[torch.argmax(pd_[mids] @ proto)].item())
                    intra = po @ po[seed]
                    cross = torch.zeros(K, device=dev, dtype=fwd.dtype).index_add_(0, labels, fwd) / cnt
                    comb = cross * intra
                    aw[seed] = 1.0
                    comb = comb * aw
                    masks[cls] = (comb[labels] > model.merge_threshold).reshape(h, w)
                T.lap("aggregate")
                for cls in classes:
                    masks[cls] = model._finalize_mask(masks[cls], tgt)
                T.lap("finalize")
                return masks

            def lib_frame(img, classes, T):
                T.start()
                masks = {}
                for cls in classes:
                    r = refs[refs.cls == cls].sort_values("shot").head(k)
                    part = "hand" if cls == "hand" else "obj"
                    for key in r.key:
                        model.set_reference(Image.open(d / "refs" / f"{key}.jpg").convert("RGB"),
                                            Image.open(d / "refs" / f"{key}_{part}.png"))
                    model.set_target(img)
                    masks[cls] = model.segment()
                T.lap("total")
                return masks

            print(f"== size {size}, shots {k}", flush=True)
            for i, q in enumerate(qs.itertuples()):
                img = Image.open(d / "queries" / f"{q.key}.jpg").convert("RGB")
                classes = ("hand", q.grasp_obj)
                Ts, Tf = Timer(dev), Timer(dev)
                ms = stock_frame(img, classes, Ts)
                mf = fast_frame(img, classes, Tf)
                if i < a.warmup:
                    continue
                for path, T in (("stock", Ts), ("fast", Tf)):
                    rows.append({"size": size, "shots": k, "key": q.key, "path": path, **T.t,
                                 "total": sum(v for n, v in T.t.items() if n != "ref_cache")})
                for cls in classes:
                    part = "hand" if cls == "hand" else "obj"
                    m1, m2 = ms[cls].cpu().numpy().astype(bool), mf[cls].cpu().numpy().astype(bool)
                    gt = np.asarray(Image.open(d / "queries" / f"{q.key}_{part}.png")) > 127
                    u = (m1 | m2).sum()
                    parity.append({"size": size, "shots": k, "key": q.key, "part": part,
                                   "iou": float((m1 & m2).sum() / u) if u else 1.0, "stock_px": int(m1.sum()),
                                   "fast_px": int(m2.sum()),
                                   "stock_box_iou": box_iou(box_of(largest_cc(m1)), box_of(gt)),
                                   "fast_box_iou": box_iou(box_of(largest_cc(m2)), box_of(gt))})
                if i - a.warmup < a.check_stock:
                    Tl = Timer(dev)
                    ml = lib_frame(img, classes, Tl)
                    for cls in classes:
                        m0, m1 = ml[cls].cpu().numpy().astype(bool), ms[cls].cpu().numpy().astype(bool)
                        u = (m0 | m1).sum()
                        parity.append({"size": size, "shots": k, "key": q.key, "part": "lib_vs_stock:" + cls[:4],
                                       "iou": float((m0 & m1).sum() / u) if u else 1.0, "stock_px": int(m1.sum()),
                                       "fast_px": int(m0.sum())})
                    rows.append({"size": size, "shots": k, "key": q.key, "path": "library", "total": Tl.t["total"]})
                if (i + 1) % 10 == 0:
                    print(f"  {i + 1}/{len(qs)}", flush=True)
        del model

    # backbone cost of the prompted amodal head: one ViT-L forward on a 512 crop
    x = torch.randn(1, 3, 512, 512, device=dev)
    T = Timer(dev)
    for i in range(a.warmup + 10):
        T.start()
        if dev == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                enc.get_intermediate_layers(x, n=1, reshape=True)
        else:
            enc.get_intermediate_layers(x, n=1, reshape=True)
        if i >= a.warmup:
            T.lap("vitl_512")
    head_ms = T.t["vitl_512"] / 10

    df, pr = pd.DataFrame(rows), pd.DataFrame(parity)
    df.to_parquet(out / "timing.parquet")
    pr.to_parquet(out / "parity.parquet")
    stages = ["ref_cache", "encode", "debias", "match", "cluster_dist", "cluster_fit", "aggregate", "finalize", "total"]
    summ = df.groupby(["size", "shots", "path"])[[s for s in stages if s in df]].median().round(1)
    par = pr.groupby(["size", "shots", "part"]).iou.agg(["mean", "min", "count"]).round(4)
    acc = pr[pr.part.isin(["hand", "obj"])].groupby(["size", "shots", "part"])[["stock_box_iou", "fast_box_iou"]]
    acc = acc.mean().round(4).join(pr[pr.part.isin(["hand", "obj"])].assign(
        d=lambda x: x.fast_box_iou - x.stock_box_iou).groupby(["size", "shots", "part"]).d.agg(
        frames_fast_better=lambda v: int((v > 0.05).sum()), frames_stock_better=lambda v: int((v < -0.05).sum())))
    txt = (f"device {gpu}\nmedian ms per frame (hand + object), {a.n} frames\n{summ.to_string()}\n\n"
           f"mask IoU fast vs stock (and library vs stock re-implementation)\n{par.to_string()}\n\n"
           f"box IoU vs GT modal box (largest component), stock vs fast\n{acc.to_string()}\n\n"
           f"ViT-L forward on a 512 crop (amodal head backbone): {head_ms:.1f} ms\n")
    print(txt, flush=True)
    (out / "summary.txt").write_text(txt)
    (out / "summary.json").write_text(json.dumps({"device": gpu, "vitl_512_ms": head_ms}))


if __name__ == "__main__":
    main()
