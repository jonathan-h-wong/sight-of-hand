"""Range reads from a multi-disk (zip -s) archive on S3: parts .z01 .. .zNN + .zip, entry offsets relative to the
entry's own disk. central_dir() -> entries with a global offset into the parts' concatenation; read() an entry."""
import struct
import zlib

import boto3

_s3 = boto3.client("s3")


def _size(B, k):
    return _s3.head_object(Bucket=B, Key=k)["ContentLength"]


def _rng(B, K, starts, a, b):
    out = []
    for k, s, n in zip(K, starts, [starts[i + 1] - starts[i] for i in range(len(K))]):
        lo, hi = max(a, s), min(b, s + n)
        if lo < hi:
            out.append(_s3.get_object(Bucket=B, Key=k, Range=f"bytes={lo - s}-{hi - s - 1}")["Body"].read())
    return b"".join(out)


def central_dir(B, K):
    sizes = [_size(B, k) for k in K]
    starts = [0]
    for n in sizes:
        starts.append(starts[-1] + n)
    last = K[-1]
    tail = _s3.get_object(Bucket=B, Key=last, Range=f"bytes={max(0, sizes[-1] - 65536)}-{sizes[-1] - 1}")["Body"].read()
    j = tail.rfind(b"PK\x06\x06")
    if j >= 0:
        cd_disk, = struct.unpack("<I", tail[j + 20:j + 24])
        cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
    else:
        i = tail.rfind(b"PK\x05\x06")
        cd_disk, = struct.unpack("<H", tail[i + 6:i + 8])
        cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    g = starts[cd_disk] + cd_off
    cd = _rng(B, K, starts, g, g + cd_size)
    ents, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        meth, = struct.unpack("<H", cd[p + 10:p + 12])
        csz, usz = struct.unpack("<II", cd[p + 20:p + 28])
        nl, el, cl, disk = struct.unpack("<HHHH", cd[p + 28:p + 36])
        lho, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode("utf8", "replace")
        ex = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q + 4 <= len(ex):
            hid, hl = struct.unpack("<HH", ex[q:q + 4])
            d = ex[q + 4:q + 4 + hl]
            r = 0
            if hid == 1:
                if usz == 0xFFFFFFFF:
                    usz, = struct.unpack("<Q", d[r:r + 8]); r += 8
                if csz == 0xFFFFFFFF:
                    csz, = struct.unpack("<Q", d[r:r + 8]); r += 8
                if lho == 0xFFFFFFFF:
                    lho, = struct.unpack("<Q", d[r:r + 8]); r += 8
                if disk == 0xFFFF:
                    disk, = struct.unpack("<I", d[r:r + 4]); r += 4
            q += 4 + hl
        ents.append(dict(name=name, method=meth, csize=csz, usize=usz, offset=starts[disk] + lho))
        p += 46 + nl + el + cl
    return dict(K=list(K), starts=starts, entries=ents)


def read(B, z, e):
    a = e["offset"]
    h = _rng(B, z["K"], z["starts"], a, a + 30)
    assert h[:4] == b"PK\x03\x04", (e["name"], h[:4])
    nl, el = struct.unpack("<HH", h[26:30])
    d = _rng(B, z["K"], z["starts"], a + 30 + nl + el, a + 30 + nl + el + e["csize"])
    return d if e["method"] == 0 else zlib.decompressobj(-15).decompress(d)
