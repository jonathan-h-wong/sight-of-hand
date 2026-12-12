# usage: python viz_cycles.py N out.jpg [seed]
# Appearance checkpoint: Cycles (m2_scene_v3c) | Embree (m2_scene_v2) | DexYCB, each row a full frame, hand crop and
# object crop (square on the visible-label box, pad 1.5; no matte, so the surroundings show too).
import io, sys, tarfile, numpy as np, boto3, cv2
from PIL import Image
s3 = boto3.client('s3'); B = 'xray-hands'
N = int(sys.argv[1]); SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SETS = [('m2_scene_v3c', 'Cycles (v3c)', 'val_'), ('m2_scene_v2', 'Embree (v2)', 'val_'),
        ('b0_dexycb_s0_v1', 'DexYCB', 'test_')]


def frames(d, prefix, n, rng):
    ks = [o['Key'] for p in s3.get_paginator('list_objects_v2').paginate(Bucket=B, Prefix=f'train/{d}/shards/{prefix}')
          for o in p.get('Contents', []) if o['Key'].endswith('.tar')]
    out = []
    for sh in rng.permutation(ks):
        raw = {}
        with tarfile.open(fileobj=io.BytesIO(s3.get_object(Bucket=B, Key=sh)['Body'].read())) as tf:
            for m in tf:
                if not m.isfile():
                    continue
                k, e = m.name.split('.', 1)
                raw.setdefault(k, {})[e] = tf.extractfile(m).read()
        good = [k for k, f in raw.items() if 'jpg' in f and 'png' in f]
        for k in rng.permutation(good)[:max(2, n // max(1, len(ks) // 2))]:
            img = np.asarray(Image.open(io.BytesIO(raw[k]['jpg'])).convert('RGB'))
            lab = np.asarray(Image.open(io.BytesIO(raw[k]['png'])))
            if (lab == 1).sum() < 400 or (lab == 2).sum() < 400:
                continue
            out.append((img, lab))
            if len(out) == n:
                return out
    return out


def crop(img, m, pad=1.5, S=240):
    ys, xs = np.where(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    r = max(ys.max() - ys.min(), xs.max() - xs.min()) * pad / 2 + 4
    M = np.float32([[S / (2 * r), 0, S / 2 - cx * S / (2 * r)], [0, S / (2 * r), S / 2 - cy * S / (2 * r)]])
    return cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)


H = 240


def row(img, lab, t):
    f = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H), interpolation=cv2.INTER_AREA)
    r = np.concatenate([f, crop(img, lab == 1), crop(img, lab == 2)], 1)
    cv2.putText(r, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return r


rng = np.random.default_rng(SEED)
cols = []
for d, name, pre in SETS:
    fr = frames(d, pre, N, rng)
    cols.append(np.concatenate([row(i, l, name) for i, l in fr], 0))
h = min(c.shape[0] for c in cols)
sep = np.full((h, 12, 3), 255, np.uint8)
out = np.concatenate([cols[0][:h], sep, cols[1][:h], sep, cols[2][:h]], 1)
Image.fromarray(out).save(sys.argv[2], quality=88)
print(out.shape)
