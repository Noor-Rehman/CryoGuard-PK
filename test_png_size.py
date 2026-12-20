"""Which PNG encoding is smallest for the overlay masks?"""
import base64
import io
import json

import numpy as np
from PIL import Image

ev = json.loads(open(r"C:\Users\hello\Downloads\CryoGuard\data\processed\evi.json",
                     encoding="utf-8").read())


def dec(u):
    return np.array(Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))))


def size(img, **kw):
    b = io.BytesIO()
    img.save(b, "PNG", optimize=True, **kw)
    return len(b.getvalue())


def to_p(a):
    """RGBA -> P with tRNS (transparent index 0)."""
    h, w, _ = a.shape
    alpha = a[..., 3]
    rgb = a[..., :3].reshape(-1, 3)
    # unique colors (incl. transparent black)
    key = (a[..., 0].astype(np.int32) << 16) | (a[..., 1].astype(np.int32) << 8) | a[..., 2]
    key = np.where(alpha > 0, key + 1, 0)               # 0 = transparent
    vals, inv = np.unique(key, return_inverse=True)
    pal = []
    for v in vals:
        if v == 0:
            pal += [0, 0, 0]
        else:
            i = int(np.argmax(key.ravel() == v))
            pal += list(a.reshape(-1, 4)[i, :3])
    im = Image.fromarray(inv.reshape(h, w).astype(np.uint8), "P")
    im.putpalette(pal + [0, 0, 0] * (256 - len(vals)))
    return im, len(vals)


cases = ["layers/snow/2021", "change/snow/2023", "layers/lake/2020", "change/lake/2024"]
for path in cases:
    g = ev
    for k in path.split("/"):
        g = g[k]
    a = dec(g)
    cur = len(g)
    im, ncol = to_p(a)
    p8 = size(im, transparency=0)
    try:
        p2 = size(im, bits=2 if ncol <= 4 else 4, transparency=0)
    except Exception as e:                                  # noqa: BLE001
        p2 = f"ERR {e}"
    # half-res RGBA
    small = Image.fromarray(a).resize((a.shape[1] // 2, a.shape[0] // 2), Image.NEAREST)
    half = size(small)
    # grayscale+alpha? no - two colors
    print(f"{path:<20} rgba={cur:>7}  P8={p8:>7}  Pbits={p2}  "
          f"ncol={ncol}  halfRGBA={half}")


def b64(n):
    return -(-n * 4 // 3)


tot = 0
for grp in ("layers", "change"):
    for k, v in ev[grp].items():
        if isinstance(v, dict):
            for u in v.values():
                tot += len(u)
        else:
            tot += len(v)
print("current total b64:", tot)
