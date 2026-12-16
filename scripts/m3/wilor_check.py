"""WiLoR (frozen) as the hand localizer on box-test-layout frames (prep_head_check.py output), GPU.

Per frame: WiLoR's YOLO hand detector (boxes, handedness class, confidence; conf >= --conf) and the WiLoR MANO
regressor on every detection (demo.py's pipeline: ViTDetDataset with rescale_factor 2.0, cam_crop_to_full, projection
with WiLoR's focal length and the image centre). Per detection writes: detector box, class, confidence, the projected
mesh's box (clipped to the image), and the projected 21 keypoints (OpenPose order); plus the projected mesh silhouette
of every detection to <out>/mesh/<key>_<i>.png. Rows -> <out>/rows.parquet. Batch-1 latency on --latency frames.

    python wilor_check.py --data DIR --wilor /workspace/WiLoR --out OUT [--conf 0.1] [--latency 40]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--wilor", required=True, help="WiLoR repo checkout with pretrained_models/ and mano_data/")
    ap.add_argument("--conf", type=float, default=0.1, help="detector threshold (the demo uses 0.3; lower is kept "
                    "so recall can be scored at any threshold)")
    ap.add_argument("--rescale", type=float, default=2.0)
    ap.add_argument("--latency", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import os
    import torch
    os.chdir(a.wilor)  # load_wilor resolves mano_data/ relative to the repo
    sys.path.insert(0, a.wilor)
    import types

    class _Stub(types.ModuleType):  # wilor.utils imports its pyrender renderers (EGL); nothing here renders
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return type(name, (), {"__init__": lambda *x, **k: None})
    sys.modules.setdefault("pyrender", _Stub("pyrender"))
    from ultralytics import YOLO
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.models import load_wilor
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full
    d, out = Path(a.data), Path(a.out)
    (out / "mesh").mkdir(parents=True, exist_ok=True)
    model, cfg = load_wilor(checkpoint_path="./pretrained_models/wilor_final.ckpt",
                            cfg_path="./pretrained_models/model_config.yaml")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    det = YOLO("./pretrained_models/detector.pt").to(dev)
    print(f"detector classes: {det.names}", flush=True)
    faces = np.asarray(model.mano.faces, np.int64)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    qs = pd.read_parquet(d / "queries.parquet")

    def run(img):
        t = [time.time()]
        r = det(img, conf=a.conf, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        cls = r.boxes.cls.cpu().numpy() if len(r.boxes) else np.zeros(0)
        conf = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
        sync()
        t.append(time.time())
        res = []
        if len(boxes):
            ds = ViTDetDataset(cfg, img, boxes, cls.astype(np.float32), rescale_factor=a.rescale)
            for batch in torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=0):
                batch = recursive_to(batch, dev)
                with torch.no_grad():
                    o = model(batch)
                mult = 2 * batch["right"] - 1
                pc = o["pred_cam"]
                pc[:, 1] = mult * pc[:, 1]
                isz = batch["img_size"].float()
                f = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * isz.max()
                ct = cam_crop_to_full(pc, batch["box_center"].float(), batch["box_size"].float(), isz, f).cpu().numpy()
                for n in range(len(ct)):
                    s = 2 * float(batch["right"][n]) - 1
                    v = o["pred_vertices"][n].float().cpu().numpy()
                    j = o["pred_keypoints_3d"][n].float().cpu().numpy()
                    v[:, 0] *= s
                    j[:, 0] *= s
                    W_, H_ = isz[n].cpu().numpy()
                    K = np.array([[float(f), 0, W_ / 2], [0, float(f), H_ / 2], [0, 0, 1]])
                    pv, pj = v + ct[n], j + ct[n]
                    res.append(((pv @ K.T)[:, :2] / pv[:, 2:3], (pj @ K.T)[:, :2] / pj[:, 2:3]))
        sync()
        t.append(time.time())
        return boxes, cls, conf, res, (t[1] - t[0], t[2] - t[1])

    rows, t0 = [], time.time()
    for i, q in enumerate(qs.itertuples()):
        img = cv2.imread(str(d / "queries" / f"{q.key}.jpg"))
        H, W = img.shape[:2]
        boxes, cls, conf, res, _ = run(img)
        for k in range(len(boxes)):
            uv, kp = res[k]
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(uv[tri]).astype(np.int32) for tri in faces], 255)
            cv2.imwrite(str(out / "mesh" / f"{q.key}_{k}.png"), m)
            ys, xs = np.nonzero(m)
            mb = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
            rows.append({"key": q.key, "i": k, "det_box": boxes[k].tolist(), "cls": int(cls[k]), "conf": float(conf[k]),
                         "mesh_box": mb, "kp2d": json.dumps(np.round(kp, 1).tolist())})
        if not len(boxes):
            rows.append({"key": q.key, "i": -1})
        if (i + 1) % 100 == 0:
            pd.DataFrame(rows).to_parquet(out / "rows.parquet")
            print(f"{i + 1}/{len(qs)} frames, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(out / "rows.parquet")
    lat = []
    for k in list(qs.key[:: max(1, len(qs) // max(a.latency, 1))][:a.latency]):
        img = cv2.imread(str(d / "queries" / f"{k}.jpg"))
        _, _, _, res, (td, tw) = run(img)
        lat.append({"key": k, "detector_s": td, "wilor_s": tw, "n_hands": len(res)})
    if len(lat) <= 3:
        return
    lat = pd.DataFrame(lat).iloc[3:]  # first calls warm up
    lat.to_parquet(out / "latency.parquet")
    print("batch-1 latency (s):\n" + lat[["detector_s", "wilor_s", "n_hands"]].describe().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
