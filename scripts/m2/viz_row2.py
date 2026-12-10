import sys, numpy as np, cv2
from pathlib import Path
from PIL import Image
V = Path(sys.argv[1]); k = '20200709-subject-01__20200709_152420__836212060125__000029'
rd = lambda p: np.asarray(Image.open(p).convert("L")) > 127
img = np.asarray(Image.open(V / "dex/queries" / f"{k}.jpg").convert("RGB"))
m = {n: rd(V / "dex/queries" / f"{k}_{n}.png") for n in ("hand", "obj", "hand_amodal", "obj_amodal")}
ins = {p: rd(V / "masks" / f"{k}_{p}_k5.png") for p in ("hand", "obj")}
x0, y0, x1, y1 = 130, 250, 560, 470; S = 2
def tile(h, o, title, boxes=()):
    a = img.astype(np.float32).copy()
    for mm, c in ((h, (255, 60, 60)), (o, (60, 140, 255))):
        if mm is not None: a[mm] = 0.4 * a[mm] + 0.6 * np.array(c)
    a = np.clip(a, 0, 255).astype(np.uint8)[y0:y1, x0:x1]; a = cv2.resize(a, ((x1 - x0) * S, (y1 - y0) * S), interpolation=cv2.INTER_NEAREST)
    a = np.ascontiguousarray(a)
    for b, c, t in boxes: cv2.rectangle(a, ((b[0] - x0) * S, (b[1] - y0) * S), ((b[2] - x0) * S, (b[3] - y0) * S), c, t)
    cv2.rectangle(a, (0, 0), (a.shape[1], 24), (0, 0, 0), -1); cv2.putText(a, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return a
gh, go = [269, 324, 344, 423], [281, 416, 430, 441]
G = [(gh, (255, 255, 0), 2), (go, (0, 255, 255), 2)]
t = [tile(None, None, "image (zoom 2x)"), tile(m["hand"], m["obj"], "GT visible: hand 24% visible, scissors 48%"),
     tile(m["hand_amodal"], m["obj_amodal"], "GT amodal masks + GT boxes", G),
     tile(ins["hand"], ins["obj"], "INSID3: hand on the right fragment, object on a distractor", G),
     tile(None, None, "v2 head boxes: hand IoU 0.27, obj 0.07", G + [([312, 354, 344, 417], (255, 80, 80), 3), ([407, 417, 521, 456], (80, 160, 255), 3)]),
     tile(None, None, "synthetic head boxes: hand 0.16, obj 0.02", G + [([148, 186, 345, 421], (255, 80, 80), 3), ([20, 279, 329, 450], (80, 160, 255), 3)])]
out = np.concatenate([np.concatenate(t[:2], 1), np.concatenate(t[2:4], 1), np.concatenate(t[4:], 1)], 0)
Image.fromarray(out).save(sys.argv[2], quality=90)
