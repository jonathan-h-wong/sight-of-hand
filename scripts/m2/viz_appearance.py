# usage: python viz_appearance.py N out.jpg (needs crop_geo_val + index parquets of both sets in P)
# synthetic vs DexYCB appearance: full frame | hand crop | object crop (pad 1.5, matte as Stage 1 sees it)
import io, sys, tarfile, numpy as np, pandas as pd, boto3, cv2
from PIL import Image
sys.path.insert(0, '/home/user/sight-of-hand')
from sight_of_hand.b0 import crop as C
P = '/tmp/claude-0/s/213296363957/scratchpad/padchk'
s3 = boto3.client('s3'); B = 'xray-hands'
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
def samples(d, n, seed):
    gh = pd.read_parquet(f'{P}/{d}_hand_val.parquet').set_index('key'); go = pd.read_parquet(f'{P}/{d}_obj_val.parquet').set_index('key')
    ix = pd.read_parquet(f'{P}/{d}_index.parquet').set_index('key')
    ks = sorted(set(gh.index) & set(go.index) & set(ix.index))
    rng = np.random.default_rng(seed); ks = list(rng.choice(ks, n, replace=False))
    out = []
    for sh, kk in ix.loc[ks].reset_index().groupby('shard')['key'].apply(list).items():
        body = io.BytesIO(s3.get_object(Bucket=B, Key=f'train/{d}/shards/{sh}')['Body'].read())
        raw = {}
        with tarfile.open(fileobj=body) as tf:
            for m in tf:
                k, e = m.name.rsplit('.', 1)
                if k in kk: raw.setdefault(k, {})[e] = tf.extractfile(m).read()
        for k in kk:
            f = raw[k]; z = np.load(io.BytesIO(f['npz'])); K = z['K'].astype(np.float64)
            img = np.asarray(Image.open(io.BytesIO(f['jpg'])).convert('RGB'))
            a = ((np.asarray(Image.open(io.BytesIO(f['png']))) > 0) * 255).astype(np.uint8)
            rgba = np.concatenate([img, a[..., None]], -1)
            cr = []
            for g in (gh, go):
                im = C.crop_image(rgba, K, C.from_record(g.loc[k].to_dict())).astype(np.float32)
                cr.append((im[..., :3] * (im[..., 3:] / 255.0)).astype(np.uint8))
            out.append((img, cr[0], cr[1]))
    return out
H = 240
def row(img, h, o):
    f = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H), interpolation=cv2.INTER_AREA)
    return np.concatenate([f] + [cv2.resize(c, (H, H), interpolation=cv2.INTER_AREA) for c in (h, o)], 1)
def lab(im, t):
    im = im.copy(); cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2); return im
syn = samples('m2_scene_v2', N, 1); real = samples('b0_dexycb_s0_v1', N, 2)
cols = [np.concatenate([lab(row(*s), 'synthetic (m2_scene_v2)') for s in syn], 0),
        np.concatenate([lab(row(*r), 'DexYCB') for r in real], 0)]
sep = np.full((cols[0].shape[0], 12, 3), 255, np.uint8)
out = np.concatenate([cols[0], sep, cols[1]], 1)
Image.fromarray(out).save(sys.argv[2], quality=88)
print(out.shape)
