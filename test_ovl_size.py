"""Measure EPSG:3857 overlay PNG payload sizes (RGBA vs palette) + affine fit."""
import io
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.transform import Affine, array_bounds
from rasterio.crs import CRS

# PROJ_LIB points at pyproj's proj.db (layout v3) which rasterio's PROJ rejects;
# a proj4 string needs no database lookup.
MERC = ("+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 "
        "+k=1 +units=m +nadgrids=@null +wktext +no_defs")

ROOT = r"C:\Users\hello\Downloads\CryoGuard"
lm = np.load(ROOT + r"\data\processed\lake_masks.npz")
mask = lm["mask_2020"].astype(np.uint8)
H, W = mask.shape
print("grid", W, "x", H)

with rasterio.open(ROOT + r"\data\raw\Shisper_2020_FeatureStack.tif") as ds:
    T = ds.transform
    src_crs = ds.crs

# destination: EPSG:3857, resolution chosen so the image is ~W x H pixels
# exact bbox of the (rotated) grid footprint in 3857
tf = Transformer.from_crs(src_crs, "EPSG:3857", always_xy=True)
xs, ys = [], []
for c, r in [(0, 0), (W, 0), (0, H), (W, H)]:
    x, y = T * (c, r)
    X, Y = tf.transform(x, y)
    xs.append(X); ys.append(Y)
minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
print("3857 bbox", round(minx, 1), round(miny, 1), round(maxx, 1), round(maxy, 1))
res = max((maxx - minx) / W, (maxy - miny) / H)
dst_w = int(np.ceil((maxx - minx) / res))
dst_h = int(np.ceil((maxy - miny) / res))
dst_t = Affine(res, 0, minx, 0, -res, maxy)
print("dst", dst_w, "x", dst_h, "res", round(res, 3))

# ---- affine fit grid(px) -> 3857 px (least squares over 17x17 samples) ----
pts, dst = [], []
for cc in np.linspace(0, W, 17):
    for rr in np.linspace(0, H, 17):
        x, y = T * (cc, rr)
        X, Y = tf.transform(x, y)
        pts.append([cc, rr, 1.0])
        dst.append([(X - minx) / res, (maxy - Y) / res])
A = np.array(pts); B = np.array(dst)
coef, *_ = np.linalg.lstsq(A, B, rcond=None)
resid = np.abs(A @ coef - B)
print("affine col = %.6f*col + %.6f*row + %.3f" % (coef[0, 0], coef[1, 0], coef[2, 0]))
print("affine row = %.6f*col + %.6f*row + %.3f" % (coef[0, 1], coef[1, 1], coef[2, 1]))
print("max residual px: %.3f  mean %.3f" % (resid.max(), resid.mean()))

# ---- warp the mask to 3857 ----
out = np.zeros((dst_h, dst_w), np.uint8)
reproject(source=mask, destination=out,
          src_transform=T, src_crs=src_crs,
          dst_transform=dst_t, dst_crs=CRS.from_string(MERC),
          resampling=Resampling.nearest)
print("warped px", int(out.sum()))

rgba = np.zeros((dst_h, dst_w, 4), np.uint8)
rgba[out > 0] = (47, 168, 255, 205)


def size(img, **kw):
    b = io.BytesIO(); img.save(b, "PNG", optimize=True, **kw)
    return len(b.getvalue())


im = Image.fromarray(rgba)
print("RGBA png      ", size(im), "bytes -> b64", int(size(im) * 4 / 3))
p = im.convert("P", palette=Image.ADAPTIVE, colors=4)
print("P(4) png      ", size(p), "bytes -> b64", int(size(p) * 4 / 3))
l = Image.fromarray(np.where(out > 0, 255, 0).astype(np.uint8))
print("L  png        ", size(l), "bytes -> b64", int(size(l) * 4 / 3))

# hypothetical change layer (gain + loss) - realistic density
gain = (lm["mask_2022"].astype(bool) & ~lm["mask_2020"].astype(bool))
loss = (lm["mask_2020"].astype(bool) & ~lm["mask_2022"].astype(bool))
g2 = np.zeros((dst_h, dst_w), np.uint8)
l2 = np.zeros((dst_h, dst_w), np.uint8)
reproject(source=gain.astype(np.uint8), destination=g2,
          src_transform=T, src_crs=src_crs, dst_transform=dst_t,
          dst_crs=CRS.from_string(MERC), resampling=Resampling.nearest)
reproject(source=loss.astype(np.uint8), destination=l2,
          src_transform=T, src_crs=src_crs, dst_transform=dst_t,
          dst_crs=CRS.from_string(MERC), resampling=Resampling.nearest)
ch = np.zeros((dst_h, dst_w, 4), np.uint8)
ch[g2 > 0] = (46, 204, 113, 215)
ch[l2 > 0] = (239, 68, 68, 215)
print("change RGBA   ", size(Image.fromarray(ch)), "bytes -> b64",
      int(size(Image.fromarray(ch)) * 4 / 3))
