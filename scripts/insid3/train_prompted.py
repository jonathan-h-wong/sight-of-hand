"""Train / evaluate the prompted full-image amodal head (sight_of_hand.amodal_net.prompted), GPU.

Training prompts: real INSID3 masks (default; <key>_ins.png from insid3_train_masks.py) or corrupted GT visible
masks (--prompts synthetic). Frames from prep_prompted_train.py. Per sample: random
zoom crop (x1-1.6, mostly around the hand+object), h-flip, colour jitter; the frame -> 1024x768; prompts = visible
masks corrupted to look like INSID3 (dilate / erode, dropped chunks, forearm-like smear of the hand, stray blobs,
occasionally empty); targets = the 4 GT masks at 1/4 resolution. Loss: BCE + Dice.

Evaluation on the INSID3 box test's 727 val frames (prep_box_test.py data + box_test.py masks), prompts = INSID3
masks (largest-components rule) or GT visible masks: amodal box IoU / full coverage (padded 1.0 and 1.2) against
the GT amodal box, by hand-occlusion bin.

    python train_prompted.py --train /workspace/pa/train --val-data /workspace/data --insid3-masks /workspace/im \\
        --out /workspace/out [--bench 16,32,48] [--eval-only ckpt.pt] [--wandb --run-name NAME]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from amodal_from_insid3 import big_components, cover, gated, pad_box  # noqa: E402
from box_test import box_iou, box_of  # noqa: E402

W_IN, H_IN = 1024, 768
W_OUT, H_OUT = 256, 192
DIAG = float(np.hypot(W_OUT, H_OUT))
OCC = ["0-10", "10-30", "30-60", ">60"]


# ---------------------------------------------------------------- prompt corruption (uint8 0/1 masks, crop pixels)
def _bbox(m):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


def corrupt(m, is_hand, rng):
    if rng.random() < 0.05 or not m.any():
        return np.zeros_like(m)
    b = _bbox(m)
    size = max(b[2] - b[0], b[3] - b[1])
    if rng.random() < 0.5:  # dilate / erode
        k = max(3, int(size * rng.uniform(0.03, 0.15)) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m2 = cv2.dilate(m, ker) if rng.random() < 0.6 else cv2.erode(m, ker)
        m = m2 if m2.any() else m
    if is_hand and rng.random() < 0.4:  # forearm-like smear
        ang = rng.uniform(0, 2 * math.pi)
        L = size * rng.uniform(0.4, 1.5)
        acc = m.copy()
        for t in np.linspace(0, 1, 8):
            M = np.float32([[1, 0, math.cos(ang) * L * t], [0, 1, math.sin(ang) * L * t]])
            acc |= cv2.warpAffine(m, M, m.shape[::-1], flags=cv2.INTER_NEAREST)
        m = acc
    if rng.random() < 0.4:  # dropped chunks
        for _ in range(rng.integers(1, 4)):
            w, h = int((b[2] - b[0]) * rng.uniform(0.2, 0.5)) + 1, int((b[3] - b[1]) * rng.uniform(0.2, 0.5)) + 1
            x, y = rng.integers(b[0], max(b[0] + 1, b[2] - w + 1)), rng.integers(b[1], max(b[1] + 1, b[3] - h + 1))
            m2 = m.copy()
            m2[y:y + h, x:x + w] = 0
            m = m2 if m2.any() else m
    if rng.random() < 0.25:  # stray blob elsewhere (a distractor)
        H, W = m.shape
        r = (max(3, int(size * rng.uniform(0.15, 0.5))), max(3, int(size * rng.uniform(0.15, 0.5))))
        c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        cv2.ellipse(m, c, r, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    if not is_hand and rng.random() < 0.15:  # merged with an adjacent object
        H, W = m.shape
        c = (int(np.clip(b[2] + size * 0.3 * rng.uniform(-1, 1), 0, W - 1)), int(np.clip((b[1] + b[3]) / 2, 0, H - 1)))
        cv2.ellipse(m, c, (max(3, int(size * 0.4)), max(3, int(size * 0.3))), 0, 0, 360, 1, -1)
    return m


# ---------------------------------------------------------------- data
class TrainSet:
    def __init__(self, root, prompts="insid3", seed=0):
        self.root = Path(root)
        idx = pd.concat([pd.read_parquet(f) for f in sorted(self.root.glob("index*.parquet"))]).drop_duplicates("key")
        if prompts == "insid3":  # frames INSID3 ran on (the reference frames are skipped there)
            idx = idx[[(self.root / f"{k}_ins.png").exists() for k in idx.key]]
        self.keys, self.prompts, self.seed = list(idx.key), prompts, seed

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        import torch
        rng = np.random.default_rng((self.seed, i, random.getrandbits(32)))
        k = self.keys[i]
        img = cv2.cvtColor(cv2.imread(str(self.root / f"{k}.jpg")), cv2.COLOR_BGR2RGB)
        m = (np.asarray(Image.open(self.root / f"{k}.png")) > 127).astype(np.uint8)  # H,W,4
        if self.prompts == "insid3":  # real INSID3 masks ride along as channels 4, 5 through the crop and flip
            ins = (np.asarray(Image.open(self.root / f"{k}_ins.png"))[..., :2] > 127).astype(np.uint8)
            m = np.concatenate([m, ins], -1)
        H, W = img.shape[:2]
        s = rng.uniform(1.0, 1.6) if rng.random() < 0.7 else 1.0
        cw, ch = int(W / s), int(H / s)
        ub = _bbox(m[..., 2] | m[..., 3])
        if ub is not None and rng.random() < 0.7:
            cx = (ub[0] + ub[2]) / 2 + rng.normal(0, cw * 0.15)
            cy = (ub[1] + ub[3]) / 2 + rng.normal(0, ch * 0.15)
        else:
            cx, cy = rng.uniform(cw / 2, W - cw / 2), rng.uniform(ch / 2, H - ch / 2)
        x0 = int(np.clip(cx - cw / 2, 0, W - cw))
        y0 = int(np.clip(cy - ch / 2, 0, H - ch))
        img, m = img[y0:y0 + ch, x0:x0 + cw], m[y0:y0 + ch, x0:x0 + cw]
        if rng.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        img = np.ascontiguousarray(img).astype(np.float32)
        img = img * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)  # contrast / brightness
        g = img.mean(-1, keepdims=True)
        img = np.clip(g + (img - g) * rng.uniform(0.7, 1.3), 0, 255)  # saturation
        m = np.ascontiguousarray(m)
        if self.prompts == "insid3":
            pr, m = m[..., 4:6], m[..., :4]
        else:
            pr = np.stack([corrupt(m[..., 2].copy(), True, rng), corrupt(m[..., 3].copy(), False, rng)], -1)
        x = cv2.resize(img, (W_IN, H_IN), interpolation=cv2.INTER_LINEAR) / 255.0
        p = np.clip(cv2.resize(pr.astype(np.float32), (W_OUT, H_OUT), interpolation=cv2.INTER_AREA), 0, 1)
        t = np.clip(cv2.resize(m.astype(np.float32), (W_OUT, H_OUT), interpolation=cv2.INTER_AREA), 0, 1)
        # signed distance to each amodal GT mask (boundary loss): + outside, - inside, in units of the output
        # diagonal; 0 everywhere for an empty mask
        sd = np.zeros((2, H_OUT, W_OUT), np.float32)
        for c in (0, 1):
            g = (t[..., c] > 0.5).astype(np.uint8)
            if g.any() and not g.all():
                sd[c] = (cv2.distanceTransform(1 - g, cv2.DIST_L2, 5) - cv2.distanceTransform(g, cv2.DIST_L2, 5)) / DIAG
        return (torch.from_numpy(x).permute(2, 0, 1).float(), torch.from_numpy(p).permute(2, 0, 1).float(),
                torch.from_numpy(t).permute(2, 0, 1).float(), torch.from_numpy(sd))


def load_val(data, insid3_masks, shots, limit=0):
    d, im = Path(data), Path(insid3_masks)
    qs = pd.read_parquet(d / "queries.parquet")
    if limit:
        qs = qs.head(limit)
    rd = lambda p: np.asarray(Image.open(p)) > 127  # noqa: E731
    items = []
    for q in qs.itertuples():
        items.append({"q": q, "img": np.asarray(Image.open(d / "queries" / f"{q.key}.jpg").convert("RGB")),
                      "gt_vis": {p: rd(d / "queries" / f"{q.key}_{p}.png") for p in ("hand", "obj")},
                      "gt_am": {p: box_of(rd(d / "queries" / f"{q.key}_{p}_amodal.png")) for p in ("hand", "obj")},
                      "ins": {p: big_components(rd(im / f"{q.key}_{p}_k{shots}.png")) for p in ("hand", "obj")}})
    return items


def one_component(m, prompt):
    """The single connected component of m that overlaps the (slightly grown) prompt most; else the largest."""
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    score = ndimage.sum(ndimage.binary_dilation(prompt, iterations=3) if prompt.any() else m, lab, range(1, n + 1))
    if score.max() <= 0:
        score = ndimage.sum(m, lab, range(1, n + 1))
    return lab == 1 + int(np.argmax(score))


def evaluate(model, items, batch=16):
    import torch
    rows = []
    model.eval()
    for src in ("insid3", "gt_visible"):
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            x = torch.stack([torch.from_numpy(cv2.resize(it["img"], (W_IN, H_IN))).permute(2, 0, 1) for it in chunk])
            pm = [it["ins"] if src == "insid3" else it["gt_vis"] for it in chunk]
            p = torch.stack([torch.from_numpy(np.clip(np.stack([cv2.resize(m[k].astype(np.float32), (W_OUT, H_OUT),
                                                                           interpolation=cv2.INTER_AREA)
                                                                for k in ("hand", "obj")]), 0, 1))
                             for m in pm])
            with torch.autocast("cuda", torch.bfloat16):
                prob = model.predict(x.cuda().float() / 255.0, p.cuda(), size=chunk[0]["img"].shape[:2]).float().cpu().numpy()
            for it, pr in zip(chunk, prob):
                q = it["q"]
                for c, part in ((0, "hand"), (1, "obj")):
                    g = it["gt_am"][part]
                    if g is None:
                        continue
                    r = {"key": q.key, "prompt": src, "part": part, "occ_bin": q.occ_bin, "gt_box": list(g),
                         "ins_iou": box_iou(box_of(it["ins"][part]), g)}
                    pq = it["ins"][part] if src == "insid3" else it["gt_vis"][part]
                    pq = cv2.resize(pq.astype(np.uint8), pr[c].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
                    # box rules: "" / _t03 = components >= 20 % of the largest (threshold 0.5 / 0.3); _g = only the
                    # components touching the prompt; _one = the single component that overlaps the prompt most
                    for th, sfx, rule in ((0.5, "", "big"), (0.3, "_t03", "big"), (0.5, "_g", "gated"),
                                          (0.5, "_one", "one")):
                        m = pr[c] > th
                        b = box_of(big_components(m) if rule == "big" else gated(m, pq) if rule == "gated"
                                   else one_component(m, pq))
                        r.update({f"iou{sfx}": box_iou(b, g), f"empty{sfx}": b is None, f"box{sfx}": b,
                                  **{f"cov{int(f * 10)}{sfx}": cover(pad_box(b, f), g) >= 0.95 for f in (1.0, 1.2, 1.5, 2.0)}})
                    rows.append(r)
    model.head.train()
    return pd.DataFrame(rows)


def load_synth(root, limit=0):
    """Held-out synthetic frames (scripts/m2/prep_prompted_m2.py + insid3_train_masks.py): image, INSID3 prompts,
    GT visible masks and GT amodal boxes."""
    root = Path(root)
    idx = pd.concat([pd.read_parquet(f) for f in sorted(root.glob("index*.parquet"))]).drop_duplicates("key")
    idx = idx[[(root / f"{k}_ins.png").exists() for k in idx.key]]
    if limit:
        idx = idx.head(limit)
    items = []
    for r in idx.itertuples():
        m = np.asarray(Image.open(root / f"{r.key}.png")) > 127
        ins = np.asarray(Image.open(root / f"{r.key}_ins.png"))[..., :2] > 127
        occ = 1 - float(getattr(r, "hand_visible_frac", 1.0))
        q = argparse.Namespace(key=r.key, occ_bin=OCC[int(np.searchsorted([0.1, 0.3, 0.6], occ, side="right"))])
        items.append({"q": q, "img": np.asarray(Image.open(root / f"{r.key}.jpg").convert("RGB")),
                      "gt_vis": {"hand": m[..., 2], "obj": m[..., 3]},
                      "gt_am": {"hand": box_of(m[..., 0]), "obj": box_of(m[..., 1])},
                      "ins": {"hand": big_components(ins[..., 0]), "obj": big_components(ins[..., 1])}})
    return items


def box_errors(df):
    """Deployed-box error table (INSID3 prompts, probability 0.3) in sight_of_hand.joint.boxcrop's jitter format."""
    from sight_of_hand.joint.boxcrop import box_error_stats
    out = {}
    for part in ("hand", "obj"):
        d = df[(df.prompt == "insid3") & (df.part == part) & ~df.empty_t03]
        gt = np.stack([np.asarray(b, np.float64) for b in d.gt_box])
        st = box_error_stats(np.stack([np.asarray(b, np.float64) for b in d.box_t03]), gt)
        out[part] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in st.items()}
        out[part]["n"], out[part]["empty_frac"] = int(len(d)), float(df[(df.prompt == "insid3") & (df.part == part)].empty_t03.mean())
    return out


def summarize(df):
    s = df.groupby(["prompt", "part"])[["iou", "cov10", "cov12", "cov15", "cov20", "iou_t03", "cov12_t03", "cov15_t03",
                                         "iou_g", "cov15_g", "iou_one", "cov15_one", "ins_iou", "empty"]].mean().round(3)
    b = df.groupby(["prompt", "part", "occ_bin"])[["iou", "cov12"]].mean().round(3).unstack("occ_bin")
    b = b.reindex(columns=[(m, o) for m in ("iou", "cov12") for o in OCC if (m, o) in b.columns])
    return s, b


# ---------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train")
    ap.add_argument("--val-data", help="DexYCB box-test frames (prep_box_test.py); M2: a real-image transfer check")
    ap.add_argument("--insid3-masks")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--bench", default="", help="comma-separated batch sizes: time each, print the best, exit")
    ap.add_argument("--bench-steps", type=int, default=25)
    ap.add_argument("--eval-only", default="")
    ap.add_argument("--val-sets", default="", help="--eval-only: more DexYCB-layout sets, name=data_dir:masks_dir,...")
    ap.add_argument("--prompts", default="insid3", choices=["insid3", "synthetic"],
                    help="training prompts: real INSID3 masks (<key>_ins.png) or corrupted GT visible masks")
    ap.add_argument("--synth-val", help="held-out synthetic frames with INSID3 masks (M2): evaluated at every eval, "
                    "and the final box errors written as jitter.json")
    ap.add_argument("--prompt-reg", type=float, default=0.0,
                    help="weight of the prompt-consistency term (prompt_reg: cover the INSID3 prompt, stay within it "
                    "grown by --prompt-margin, or under the other part's); 0 = off")
    ap.add_argument("--prompt-margin", type=int, default=8, help="prompt growth, output px (256 x 192)")
    ap.add_argument("--prompt-reg-parts", default="obj", help="parts the term applies to: obj | hand | hand,obj")
    ap.add_argument("--boundary-loss", type=float, default=0.0, help="weight of the boundary (signed-distance) loss")
    ap.add_argument("--compact-loss", type=float, default=0.0, help="weight of the one-blob spread loss")
    ap.add_argument("--shape-parts", default="obj", help="parts the boundary / one-blob losses apply to")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--run-name", default="prompted_amodal")
    a = ap.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from sight_of_hand.amodal_net.prompted import PromptedAmodalNet
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = PromptedAmodalNet().cuda()
    n_par = sum(p.numel() for p in model.head.parameters())
    print(f"head parameters: {n_par / 1e6:.2f}M", flush=True)

    if a.eval_only:
        # --eval-only name=ckpt[,name=ckpt...] (a bare path is named "head"); --synth-val name=dir[,...] (a bare dir
        # is named "synth"). Every head on every set (DexYCB box-test val if --val-data); rows to eval_rows.parquet.
        named = lambda s, d: [(x.split("=", 1) if "=" in x else (d, x)) for x in s.split(",") if x]  # noqa: E731
        sets = [("dexycb", load_val(a.val_data, a.insid3_masks, a.shots, a.val_limit))] if a.val_data else []
        for n, dm in named(a.val_sets or "", "val"):  # more box-test-layout sets: name=data_dir:insid3_masks_dir
            d, mk = dm.split(":", 1)
            sets.append((n, load_val(d, mk, a.shots, a.val_limit)))
        sets += [(n, load_synth(d, a.val_limit)) for n, d in named(a.synth_val or "", "synth")]
        for n, items in sets:
            print(f"eval set {n}: {len(items)} frames", flush=True)
        dfs = []
        for hn, ck in named(a.eval_only, "head"):
            model.head.load_state_dict(torch.load(ck, map_location="cuda", weights_only=False)["head"])
            for n, items in sets:
                df = evaluate(model, items)
                dfs.append(df.assign(head=hn, set=n))
                print(f"=== head {hn} on {n}", flush=True)
                for t in summarize(df):
                    print(t.to_string(), flush=True)
        df = pd.concat(dfs)
        df.to_parquet(out / "eval_rows.parquet")
        m = df[df.prompt == "insid3"].groupby(["head", "set", "part"])[["iou", "cov15", "iou_g", "cov15_g", "iou_one",
                                                                        "cov15_one", "ins_iou"]].mean().round(3)
        print("=== SUMMARY (INSID3 prompts)\n" + m.to_string(), flush=True)
        return

    ds = TrainSet(a.train, a.prompts)
    print(f"train frames: {len(ds)}", flush=True)

    def loader(bs):
        return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=a.workers, drop_last=True,
                          pin_memory=True, persistent_workers=True, prefetch_factor=4)

    def loss_fn(logits, t):
        lf = logits.float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lf, t)
        p = torch.sigmoid(lf)
        inter = (p * t).sum((2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + t.sum((2, 3)) + 1)
        return bce + dice.mean(), bce, dice.mean()

    PARTS = torch.tensor([float(x in a.prompt_reg_parts.split(",")) for x in ("hand", "obj")], device="cuda")

    def prompt_reg(logits, p):
        """Prompt-consistency term (--prompt-reg): the amodal hand / object should cover its INSID3 prompt and stay
        within the prompt grown by --prompt-margin px, or under the other part's grown prompt (an object behind the
        fingers, a hand behind the object). Trades some amodal extent under heavy occlusion for following the
        prompt instead of whatever sits next to the hand. Channels with an empty prompt are skipped. Default: the object
        only (INSID3's hand prompt often runs up the forearm, and the hand already transfers)."""
        lf, pb = logits[:, :2].float(), (p > 0.5).float()
        k = 2 * a.prompt_margin + 1
        grown = torch.nn.functional.max_pool2d(pb, k, stride=1, padding=a.prompt_margin)
        allowed = torch.maximum(grown, grown.flip(1))  # own or the other part's grown prompt
        has = (pb.sum((2, 3)) > 0).float() * PARTS  # B, 2: parts with a prompt and in --prompt-reg-parts
        neg = torch.nn.functional.binary_cross_entropy_with_logits(lf, torch.zeros_like(lf), reduction="none")
        pos = torch.nn.functional.binary_cross_entropy_with_logits(lf, torch.ones_like(lf), reduction="none")
        out_ = (neg * (1 - allowed)).sum((2, 3)) / ((1 - allowed).sum((2, 3)) + 1)
        in_ = (pos * pb).sum((2, 3)) / (pb.sum((2, 3)) + 1)
        return ((out_ + in_) * has).sum() / (has.sum() + 1e-6)

    PARTS_SHAPE = torch.tensor([float(x in a.shape_parts.split(",")) for x in ("hand", "obj")], device="cuda")

    def boundary_loss(logits, sd):
        """Boundary loss (Kervadec et al. 2019): mean of p x signed distance to the GT amodal mask. Probability
        outside the mask costs in proportion to its distance from it (a second blob on a neighbouring object costs
        more than a loose edge); inside, it rewards p -> 1. Amodal channels of --shape-parts."""
        pr = torch.sigmoid(logits[:, :2].float())
        return ((pr * sd).mean((2, 3)) * PARTS_SHAPE).sum(1).mean()

    def compact_loss(logits, t):
        """One-blob term: the predicted amodal mask's spatial spread (std of x and y over its probability mass, in
        image fractions) may not exceed the GT mask's. Two separated blobs, or a mask smeared over a neighbour,
        spread far more than one object. Amodal channels of --shape-parts that have GT."""
        # probability below 0.1 is ignored: faint background over the whole frame would otherwise dominate the spread
        pr, tt = torch.relu(torch.sigmoid(logits[:, :2].float()) - 0.1) / 0.9, t[:, :2].float()
        B, C, H, W = pr.shape
        ys = torch.linspace(0, H / W, H, device=pr.device).view(1, 1, H, 1)
        xs = torch.linspace(0, 1, W, device=pr.device).view(1, 1, 1, W)

        def spread(m):
            n = m.sum((2, 3)) + 1e-3
            mx, my = (m * xs).sum((2, 3)) / n, (m * ys).sum((2, 3)) / n
            vx = (m * (xs - mx[..., None, None]) ** 2).sum((2, 3)) / n
            vy = (m * (ys - my[..., None, None]) ** 2).sum((2, 3)) / n
            return torch.sqrt(vx + vy + 1e-6)
        has = (tt.sum((2, 3)) > 1).float() * PARTS_SHAPE
        ex = torch.relu(spread(pr) - spread(tt)) * has
        return ex.sum() / (has.sum() + 1e-6)

    if a.bench:
        res = {}
        for bs in [int(b) for b in a.bench.split(",")]:
            opt = torch.optim.AdamW(model.head.parameters(), lr=1e-4)
            try:
                it, t0 = iter(loader(bs)), None
                for s in range(a.bench_steps):
                    if s == 5:
                        torch.cuda.synchronize()
                        t0 = time.time()
                    x, p, t, sd = (v.cuda(non_blocking=True) for v in next(it))
                    with torch.autocast("cuda", torch.bfloat16):
                        loss = loss_fn(model(x, p), t)[0]
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()
                sps = bs * (a.bench_steps - 5) / (time.time() - t0)
                res[bs] = sps
                print(f"bench batch {bs}: {sps:.1f} samples/s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                      flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"bench batch {bs}: OOM", flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        best = max(res, key=res.get)
        print(f"BEST_BATCH {best}", flush=True)
        return

    val = load_val(a.val_data, a.insid3_masks, a.shots, a.val_limit) if a.val_data else []
    print(f"val frames: {len(val)}", flush=True)
    sval = load_synth(a.synth_val, a.val_limit) if a.synth_val else []
    if sval:
        print(f"synthetic held-out frames: {len(sval)}", flush=True)
    opt = torch.optim.AdamW(model.head.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    wb = None
    if a.wandb:
        import wandb
        wb = wandb.init(project="sight-of-hand-b0", name=a.run_name, id=a.run_name, resume="allow", dir=str(out),
                        config=vars(a) | {"head_params": n_par})
    step, t0, it = 0, time.time(), iter(loader(a.batch))
    model.head.train()
    while step < a.steps:
        try:
            x, p, t, sd = next(it)
        except StopIteration:
            it = iter(loader(a.batch))
            x, p, t, sd = next(it)
        x, p, t, sd = (v.cuda(non_blocking=True) for v in (x, p, t, sd))
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x, p)
            loss, bce, dice = loss_fn(logits, t)
            z = torch.zeros((), device=x.device)
            reg = prompt_reg(logits, p) if a.prompt_reg > 0 else z
            bnd = boundary_loss(logits, sd) if a.boundary_loss > 0 else z
            cmp_ = compact_loss(logits, t) if a.compact_loss > 0 else z
            loss = loss + a.prompt_reg * reg + a.boundary_loss * bnd + a.compact_loss * cmp_
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 50 == 0:
            el = time.time() - t0
            print(f"step {step}/{a.steps} loss {loss.item():.4f} (bce {bce.item():.4f} dice {dice.item():.4f} "
                  f"prompt_reg {reg.item():.4f} boundary {bnd.item():.4f} compact {cmp_.item():.4f}) "
                  f"lr {sched.get_last_lr()[0]:.2e} {step / el:.2f} it/s ETA {(a.steps - step) / (step / el) / 60:.0f} min",
                  flush=True)
            if wb:
                wb.log({"loss": loss.item(), "bce": bce.item(), "dice": dice.item(), "prompt_reg": reg.item(), "boundary": bnd.item(), "compact": cmp_.item(),
                        "lr": sched.get_last_lr()[0]}, step=step)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"head": model.head.state_dict(), "step": step, "args": vars(a)}, out / "ckpt.pt")
        if step % a.eval_every == 0 or step == a.steps:
            for name, items, sfx in (("eval", val, ""), ("synth", sval, "_synth")):
                if not items:
                    continue
                df = evaluate(model, items)
                df.to_parquet(out / f"eval_rows{sfx}_{step}.parquet")
                s, b = summarize(df)
                print(f"== {name} @ {step}\n{s.to_string()}\n{b.to_string()}", flush=True)
                if wb:
                    wb.log({f"{name}/{pr}/{pa}/{m}": float(s.loc[(pr, pa), m]) for (pr, pa) in s.index
                            for m in ("iou", "cov10", "cov12", "cov15", "cov20")}, step=step)
                if sfx and step == a.steps:
                    je = box_errors(df)
                    (out / "jitter.json").write_text(json.dumps(je))
                    print("box errors (synthetic held-out, INSID3 prompts, t 0.3):",
                          {p: {k: je[p][k] for k in ("sd_centre", "sd_logscale", "mean_logscale", "n", "empty_frac")}
                           for p in je}, flush=True)
    if wb:
        wb.finish()
    (out / "done.json").write_text(json.dumps({"steps": step, "minutes": (time.time() - t0) / 60}))


if __name__ == "__main__":
    main()
