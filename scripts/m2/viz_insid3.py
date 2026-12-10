"""INSID3 outputs, synthetic vs real: per row query | GT visible masks | INSID3 masks (mask IoU) | the 5 object references.
Usage: insid3_fig.py synth <chk dir> <out.jpg>   |   insid3_fig.py real <viz dir> <out.jpg>"""
import sys, numpy as np, pandas as pd, cv2
from pathlib import Path
from PIL import Image
mode, R, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
TW, TH = 480, 360
HC, OC = np.array((255, 60, 60)), np.array((60, 140, 255))
rd = lambda p: np.asarray(Image.open(p).convert("L")) > 127
def iou(a, b): u = (a | b).sum(); return float("nan") if u == 0 else (a & b).sum() / u
def overlay(img, h, o, label=None):
    a = img.astype(np.float32).copy()
    for m, c in ((h, HC), (o, OC)):
        a[m] = 0.45 * a[m] + 0.55 * c
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        a = np.ascontiguousarray(a); cv2.drawContours(a, cs, -1, tuple(int(v) for v in c), 1)
    t = cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (TW, TH), interpolation=cv2.INTER_AREA)
    if label: cv2.rectangle(t, (0, 0), (TW, 22), (0, 0, 0), -1); cv2.putText(t, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return t
def refstrip(items):  # [(img, mask)] -> 5 thumbs stacked 2 x 3 into one TW x TH tile
    tile = np.zeros((TH, TW, 3), np.uint8); w, h = TW // 3, TH // 2
    for i, (im, m) in enumerate(items[:6]):
        a = im.astype(np.float32); a[~m] *= 0.35
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        a = np.ascontiguousarray(np.clip(a, 0, 255).astype(np.uint8)); cv2.drawContours(a, cs, -1, (0, 255, 0), 2)
        ys, xs = np.nonzero(m)
        if len(xs):  # zoom on the masked part (2x its box) so small objects stay visible
            cx, cy, s = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, max(xs.max() - xs.min(), (ys.max() - ys.min()) * 4 / 3) * 1.2 + 20
            x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s * 3 / 8)); a = a[y0:int(y0 + s * 3 / 4), x0:int(x0 + s)]
        r, c = divmod(i, 3); tile[r * h:(r + 1) * h, c * w:(c + 1) * w] = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    return tile
def lab(t, s):
    cv2.rectangle(t, (0, 0), (TW, 22), (0, 0, 0), -1); cv2.putText(t, s, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA); return t
rows = []
if mode == "synth":
    idx = pd.read_parquet(R / "index_part0.parquet").set_index("key")
    refs = pd.read_parquet(R / "r/refs.parquet")
    keys = [k for k in idx.index if (R / f"{k}_ins.png").exists()]
    sc = {}
    for k in keys:
        g = np.asarray(Image.open(R / f"{k}.png")) > 127; ins = np.asarray(Image.open(R / f"{k}_ins.png")) > 127
        sc[k] = (iou(ins[..., 0], g[..., 2]) + iou(ins[..., 1], g[..., 3])) / 2
    s = pd.Series(sc).dropna().sort_values()
    pick = list(s.index[[0, 3, len(s) // 10, len(s) // 4, len(s) // 2, 3 * len(s) // 4]])
    hr = refs[refs.cls == "hand"]
    for k in pick:
        img = np.asarray(Image.open(R / f"{k}.jpg").convert("RGB"))
        g = np.asarray(Image.open(R / f"{k}.png")) > 127; ins = np.asarray(Image.open(R / f"{k}_ins.png")) > 127
        uid = idx.loc[k, "grasp_obj"]; orf = refs[refs.cls == uid].sort_values("shot")
        o_items = [(np.asarray(Image.open(R / "r/refs" / f"{r.key}.jpg").convert("RGB")), rd(R / "r/refs" / f"{r.key}_obj.png")) for r in orf.itertuples()]
        rows.append(np.concatenate([lab(cv2.resize(img, (TW, TH)), f"synthetic {k[6:14]}.. {idx.loc[k, 'kind']} hand vis {idx.loc[k, 'hand_visible_frac']:.2f}"),
                                    overlay(img, g[..., 2], g[..., 3], "GT visible (red hand, blue object)"),
                                    overlay(img, ins[..., 0], ins[..., 1], f"INSID3 k5: mask IoU hand {iou(ins[..., 0], g[..., 2]):.2f} obj {iou(ins[..., 1], g[..., 3]):.2f}"),
                                    lab(refstrip(o_items), "object references (own object, rendered alone)")], 1))
    hk = hr.sort_values("shot").head(5)
    h_items = [(np.asarray(Image.open(R / "r/refs" / f"{r.key}.jpg").convert("RGB")), rd(R / "r/refs" / f"{r.key}_hand.png")) for r in hk.itertuples()]
    rows.append(np.concatenate([lab(refstrip(h_items), "hand references (5 other objects' refs)")] + [np.zeros((TH, TW, 3), np.uint8)] * 3, 1))
else:
    q = pd.read_parquet(R / "dex/queries.parquet").set_index("key"); refs = pd.read_parquet(R / "dex/refs.parquet")
    for k in [l.strip() for l in open(R / "keys.txt")]:
        img = np.asarray(Image.open(R / "dex/queries" / f"{k}.jpg").convert("RGB"))
        gh, go = rd(R / "dex/queries" / f"{k}_hand.png"), rd(R / "dex/queries" / f"{k}_obj.png")
        ih, io = rd(R / "masks" / f"{k}_hand_k5.png"), rd(R / "masks" / f"{k}_obj_k5.png")
        ob = q.loc[k, "grasp_obj"]; orf = refs[refs.cls == ob].sort_values("shot").head(5)
        o_items = [(np.asarray(Image.open(R / "dex/refs" / f"{r.key}.jpg").convert("RGB")), rd(R / "dex/refs" / f"{r.key}_obj.png")) for r in orf.itertuples()]
        rows.append(np.concatenate([lab(cv2.resize(img, (TW, TH)), f"DexYCB {ob} {q.loc[k, 'kind']} hand vis {q.loc[k, 'hand_visible_frac']:.2f}"),
                                    overlay(img, gh, go, "GT visible (red hand, blue object)"),
                                    overlay(img, ih, io, f"INSID3 k5: mask IoU hand {iou(ih, gh):.2f} obj {iou(io, go):.2f}"),
                                    lab(refstrip(o_items), f"object references ({ob}, DexYCB s0 train)")], 1))
    hk = refs[refs.cls == "hand"].sort_values("shot").head(5)
    h_items = [(np.asarray(Image.open(R / "dex/refs" / f"{r.key}.jpg").convert("RGB")), rd(R / "dex/refs" / f"{r.key}_hand.png")) for r in hk.itertuples()]
    rows.append(np.concatenate([lab(refstrip(h_items), "hand references (fixed for every query)")] + [np.zeros((TH, TW, 3), np.uint8)] * 3, 1))
Image.fromarray(np.concatenate(rows, 0)).save(OUT, quality=88); print("wrote", OUT)
