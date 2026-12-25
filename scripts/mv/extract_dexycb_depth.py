"""Aligned sensor depth (aligned_depth_to_color_<frame>.png, uint16 mm) for DexYCB keys, streamed from the raw subject
tarballs (one process per subject). Writes <out>/<key>.png (key = subject__seq__serial__frame).

    python extract_dexycb_depth.py --keys keys.txt --raw s3://xray-hands/raw/dexycb --out DIR
"""
import argparse
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def run(job):
    url, want, out = job
    p = subprocess.Popen(["aws", "s3", "cp", "--quiet", url, "-"], stdout=subprocess.PIPE)
    n = 0
    with tarfile.open(fileobj=p.stdout, mode="r|gz") as tf:
        for m in tf:
            k = want.get(m.name)
            if k:
                (Path(out) / f"{k}.png").write_bytes(tf.extractfile(m).read())
                n += 1
                if n == len(want):
                    break
    p.kill()
    return url, n, len(want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    by = {}
    for k in Path(a.keys).read_text().split():
        subj, seq, serial, frame = k.split("__")
        by.setdefault(subj, {})[f"{subj}/{seq}/{serial}/aligned_depth_to_color_{int(frame):06d}.png"] = k
    with ProcessPoolExecutor(len(by)) as ex:
        for url, n, m in ex.map(run, [(f"{a.raw}/{s}.tar.gz", w, a.out) for s, w in sorted(by.items())]):
            print(url, n, "of", m, flush=True)


if __name__ == "__main__":
    main()
