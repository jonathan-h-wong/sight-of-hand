# Side-by-side panels on DexYCB val (transfer check only): INSID3 prompts + GT amodal boxes | m2v0 synthetic head | v2 head.
# Usage: viz_head_panels.py <dir with dex/ (box_test_v1 data), masks/ (INSID3 k5), m2.parquet, m2_ckpt.pt, v2_ckpt.pt, keys.txt> <out.jpg>
import sys, numpy as np, pandas as pd, cv2, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/home/user/sight-of-hand"); sys.path.insert(0, "/home/user/sight-of-hand/scripts/insid3")
from amodal_from_insid3 import big_components
from box_test import box_of
from sight_of_hand.amodal_net.prompted import PromptedAmodalNet
V = Path(sys.argv[1]); D = V / "dex"; M = V / "masks"
import os; LABEL = os.environ.get("LABEL", "m2v0")
W_IN, H_IN, W_OUT, H_OUT = 1024, 768, 256, 192
ev = pd.read_parquet(V / "m2.parquet"); ev = ev[ev.prompt == "insid3"]
keys = [l.strip() for l in open(V / "keys.txt")]
rd = lambda p: np.asarray(Image.open(p)) > 127
net = PromptedAmodalNet(); net.features.dino.float(); net.eval()
heads = {n: torch.load(V / ck, map_location="cpu")["head"] for n, ck in (("m2v0", "m2_ckpt.pt"), ("v2", "v2_ckpt.pt"))}
def draw_box(im, b, col, t=3):
    if b is not None: cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, t)
rows = []
for k in keys:
    img = np.asarray(Image.open(D / "queries" / f"{k}.jpg").convert("RGB"))
    H, W = img.shape[:2]
    ins = {p: big_components(rd(M / f"{k}_{p}_k5.png")) for p in ("hand", "obj")}
    gt = {p: box_of(rd(D / "queries" / f"{k}_{p}_amodal.png")) for p in ("hand", "obj")}
    x = torch.from_numpy(cv2.resize(img, (W_IN, H_IN))).permute(2, 0, 1)[None].float() / 255
    pr = torch.from_numpy(np.stack([cv2.resize(ins[p].astype(np.float32), (W_OUT, H_OUT), interpolation=cv2.INTER_AREA) for p in ("hand", "obj")]))[None]
    # panel 1: image + INSID3 masks + GT amodal boxes
    a = img.copy().astype(np.float32)
    for p, c in (("hand", (255, 60, 60)), ("obj", (60, 120, 255))):
        a[ins[p]] = 0.5 * a[ins[p]] + 0.5 * np.array(c)
    a = a.astype(np.uint8)
    for p, c in (("hand", (255, 255, 0)), ("obj", (0, 255, 255))): draw_box(a, gt[p], c, 2)
    tiles = [a]
    with torch.no_grad(): f = net.features(x)
    for name, sd in heads.items():
        net.head.load_state_dict(sd)
        with torch.no_grad(): prob = torch.nn.functional.interpolate(torch.sigmoid(net.head(f, x, pr).float()), size=(H, W), mode="bilinear")[0].numpy()
        t = img.copy().astype(np.float32) * 0.45
        t[..., 0] += 140 * prob[0]; t[..., 2] += 140 * prob[1]
        t = np.clip(t, 0, 255).astype(np.uint8)
        for c, (p, col) in enumerate((("hand", (255, 80, 80)), ("obj", (80, 160, 255)))):
            draw_box(t, box_of(big_components(prob[c] > 0.3)), col, 3); draw_box(t, gt[p], (255, 255, 255), 1)
        tiles.append(t)
    e = ev[ev.key == k].set_index("part").iou_t03
    lab = [f"INSID3 masks (red hand, blue obj) + GT amodal boxes", f"synthetic head {LABEL}: box IoU hand {e.get('hand', np.nan):.2f} obj {e.get('obj', np.nan):.2f}", "real-trained head v2 (M1)"]
    for t, l in zip(tiles, lab):
        cv2.rectangle(t, (0, 0), (W, 24), (0, 0, 0), -1); cv2.putText(t, l, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    rows.append(np.concatenate(tiles, 1)); print(k, dict(e.round(2)), flush=True)
out = np.concatenate(rows, 0)
Image.fromarray(out).save(sys.argv[2], quality=88)
