"""Training frames for the prompted amodal head from M3 samples (CPU): the prep_prompted_train.py layout.

Per sample of the given split (default train) of HO3D / HOI4D / ARCTIC: <key>.jpg (the sample's image), <key>.png
(RGBA uint8 0/255 = amodal hand, amodal object, visible hand, visible object; amodal ray-cast from the sample's own
meshes, visible from its label map) and index rows (key, dataset, seq, side, grasp_obj, molmo_name, hand_hidden).
Two-hand frames give one sample per hand (keys ..__l / ..__r over the same image): the hand targets are that hand's,
so with side-specific prompts (Molmo3 "Segment the left/right hand.") the head learns to complete the prompted hand.
One tar per input shard -> s3://xray-hands/<out-prefix>/<ds>__<shard>.tar (resumable: existing tars are skipped).

    python scripts/m3/prep_prompted_m3.py --data DATA --out-prefix work/m3/prompted_train_v1 [--sets ho3d,hoi4d,arctic]
"""
import argparse
import io
import tarfile
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import m3_common as M  # noqa: E402
from prep_head_check import Meshes, obj_class  # noqa: E402
from molmo_check import obj_name  # noqa: E402
from sight_of_hand.amodal import raycast  # noqa: E402

PREFIX = {"ho3d": "train/m3_ho3d_v1", "hoi4d": "train/m3_hoi4d_v1", "arctic": "train/m3_arctic_v1",
          "e2": "eval/m3_e2_arctic_s05_ego_v1"}
_MESH = None


def _add(tf, name, data):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


def do_shard(ds, shard, rows, data, out_prefix):
    import boto3
    global _MESH
    if _MESH is None:
        _MESH = Meshes(data)
    s3 = boto3.client("s3")
    want = {r["key"]: r for r in rows}
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.tar"
        M.retry(lambda: s3.download_file(M.BUCKET, f"{PREFIX[ds]}/shards/{shard}", str(src)))
        cur, out_rows, dst = {}, [], Path(td) / "out.tar"
        with tarfile.open(src) as tin, tarfile.open(dst, "w") as tout:
            def flush(key):
                s, r = cur.pop(key), want[key]
                lab = np.asarray(Image.open(io.BytesIO(s["png"])))
                z = np.load(io.BytesIO(s["npz"]), allow_pickle=False)
                H, W = lab.shape
                K = z["K"].astype(np.float64)
                hv, hf = z["hand_v"].astype(np.float64), _MESH.faces[str(z["side"])]
                ov, of = _MESH.obj(z)
                ah = raycast.render([(hv, hf)], K, H, W, {"t": 0})["t_amodal"]
                ao = raycast.render([(ov, of)], K, H, W, {"t": 0})["t_amodal"]
                if not (ah.any() and ao.any()):
                    return
                m = np.stack([ah, ao, lab == 1, lab == 2], -1).astype(np.uint8) * 255
                _add(tout, key + ".jpg", s["jpg"])
                _add(tout, key + ".png", png(m))
                out_rows.append({"key": key, "dataset": ds, "seq": r["seq"], "side": r["side"],
                                 "grasp_obj": r["grasp_obj"], "molmo_name": obj_name(obj_class(ds, r["grasp_obj"])),
                                 "hand_hidden": float(1 - (lab == 1).sum() / max(ah.sum(), 1)), "W": W, "H": H})

            for mem in tin:
                k, ext = mem.name.rsplit(".", 1)
                if k not in want:
                    continue
                cur.setdefault(k, {})[ext] = tin.extractfile(mem).read()
                if len(cur[k]) == 3:
                    flush(k)
            idx = pd.DataFrame(out_rows)
            b = io.BytesIO()
            idx.to_parquet(b)
            _add(tout, f"index_{ds}__{shard.rsplit('.', 1)[0]}.parquet", b.getvalue())
        M.retry(lambda: s3.upload_file(str(dst), M.BUCKET, f"{out_prefix}/{ds}__{shard}"))
    return ds, shard, len(out_rows), len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="mano/ and dexycb/models")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--sets", default="ho3d,hoi4d,arctic")
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import boto3
    s3 = boto3.client("s3")
    have = {o["Key"].rsplit("/", 1)[1] for p in s3.get_paginator("list_objects_v2").paginate(
        Bucket=M.BUCKET, Prefix=a.out_prefix + "/") for o in p.get("Contents", [])}
    jobs = []
    for ds in a.sets.split(","):
        idx = M.s3_parquet(s3, f"{PREFIX[ds]}/index.parquet")
        idx = idx[(idx.split == a.split) & (idx.hand_modal_px > 0)]
        for shard, g in idx.groupby("shard"):
            if f"{ds}__{shard}" not in have:
                jobs.append((ds, shard, g[["key", "seq", "side", "grasp_obj"]].to_dict("records")))
    print(f"{len(jobs)} shards to do ({sum(len(j[2]) for j in jobs)} samples)", flush=True)
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(do_shard, ds, sh, rows, a.data, a.out_prefix) for ds, sh, rows in jobs]
        for f in as_completed(futs):
            ds, sh, k, m = f.result()
            n += k
            print(f"{ds} {sh}: {k}/{m} written; total {n}", flush=True)


if __name__ == "__main__":
    main()
