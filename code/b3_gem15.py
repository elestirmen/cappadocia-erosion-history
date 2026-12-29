r"""GEM-15 v1.1 (Google Research, CC BY 4.0) harita penceresi ve IHA ile sinama. Kural: asama9\OKUBENI.txt 3.
python b3_gem15.py indir | sina      -> bolge\00_veri\gem15\, asama9\gem15_sinama.txt"""
import os
import sys

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import from_bounds
from scipy import ndimage as ndi

from a1a_yuzey import GLO
from a8c_kayac import C, DX, R, X0, Y0
from ortak import KOK

KL = os.path.join(KOK, "bolge", "00_veri", "gem15")
KOKU = "https://storage.googleapis.com/climate-and-sustainability/gem-15_v1.1.0/p30_p30"
KUTU = (X0 - 300, Y0 - R * DX - 300, X0 + C * DX + 300, Y0 + 300)
IHA = os.path.join(os.path.dirname(KOK), "kaya-dusmesi", "00_veri", "dsm_mozaik_05m.tif")


def indir():
    os.makedirs(KL, exist_ok=True)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY=4, GDAL_HTTP_MULTIRANGE="YES"):
        for h in ("w34s38", "w35s38"):
            for b in ("dsm", "dtm"):
                with rasterio.open(f"{KOKU}/{h}/{b}/zall/mosaic.tif") as s:
                    w = from_bounds(*KUTU, s.transform).round_offsets().round_lengths()
                    w = w.intersection(rasterio.windows.Window(0, 0, s.width, s.height))
                    a = s.read(1, window=w)
                    p = dict(driver="GTiff", width=a.shape[1], height=a.shape[0], count=1, dtype="float32", crs=s.crs, transform=s.window_transform(w), nodata=np.nan, compress="deflate", predictor=3)
                    yol = os.path.join(KL, f"gem15_v11_{b}_{h}.tif")
                    with rasterio.open(yol, "w", **p) as o:
                        o.write(a, 1)
                    print(h, b, s.crs, s.descriptions[:1], s.interleaving, a.shape, "dolu", np.isfinite(a).mean().round(3), round(os.path.getsize(yol) / 1e6, 1), "MB", flush=True)


def izgara(yollar, dx=DX, r=R, c=C, rs=Resampling.average):
    o = np.full((r, c), np.nan, np.float32)
    for y in yollar:
        t = np.full((r, c), np.nan, np.float32)
        with rasterio.open(y) as s:
            reproject(rasterio.band(s, 1), t, dst_transform=from_origin(X0, Y0, dx, dx), dst_crs="EPSG:32636", dst_nodata=np.nan, resampling=rs)
        o = np.where(np.isfinite(o), o, t)
    return o


def gem(b, **k):
    return izgara([os.path.join(KL, f"gem15_v11_{b}_{h}.tif") for h in ("w34s38", "w35s38")], **k)


def sina():
    iha = izgara([IHA])
    d = np.load(os.path.join(KOK, "asama8", "girdi20.npz"))
    M = {"GLO-30": izgara(GLO, rs=Resampling.bilinear), "GEM-15 DSM": gem("dsm"), "GEM-15 DTM": gem("dtm")}
    iha[(iha < 500) | (iha > 3000)] = np.nan
    ort = np.isfinite(iha)
    with rasterio.open(IHA) as s:                                  # yalniz tam dolu hucreler
        do = np.zeros((R, C), np.float32)
        reproject((s.read(1, out_shape=(s.height // 8, s.width // 8)) > 500).astype(np.float32), do, src_transform=s.transform * s.transform.scale(s.width / (s.width // 8), s.height / (s.height // 8)), src_crs=s.crs,
                  dst_transform=from_origin(X0, Y0, DX, DX), dst_crs="EPSG:32636", resampling=Resampling.average)
    ort &= do > .99
    for z in M.values():
        ort &= np.isfinite(z)
    ort = ndi.binary_erosion(ort, iterations=2)

    def eg(z):
        gy, gx = np.gradient(np.where(np.isfinite(z), z, 1300.), DX)
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    def ince(z):
        w = np.isfinite(z).astype(float)
        return z - ndi.gaussian_filter(np.where(w > 0, z, 0), 12.5) / np.maximum(ndi.gaussian_filter(w, 12.5), 1e-3)
    ei, ii = eg(iha), ince(iha)
    sat = [f"IHA ortak alan {ort.sum() * 4e-4:.1f} km2, 20 m; harita ici bosluk: " + ", ".join(f"{k} %{100 * (~np.isfinite(z[d['talep']])).mean():.2f}" for k, z in M.items())]
    dik = {"hepsi": ort, "egim < 10": ort & (ei < 10), "10-25": ort & (ei >= 10) & (ei < 25), ">= 25": ort & (ei >= 25)}
    for k, z in M.items():
        f = z - iha
        f0 = np.median(f[ort])
        e = eg(z)
        a, b = e[ort] >= 25, ei[ort] >= 25
        sat.append(f"{k:11s} ortanca fark {f0:+.2f} m | RMSE {np.sqrt(np.mean((f[ort] - f0) ** 2)):.2f} NMAD {1.4826 * np.median(np.abs(f[ort] - f0)):.2f} m | egim hatasi {np.abs(e - ei)[ort].mean():.2f} derece, egim sapmasi {(e - ei)[ort].mean():+.2f}"
                   f" | >= 25 F1 {2 * (a & b).sum() / (a.sum() + b.sum()):.3f} | ince kabartma r {np.corrcoef(ince(z)[ort], ii[ort])[0, 1]:.3f} | RMSE egime gore " + ", ".join(f"{q} {np.sqrt(np.mean((f[m] - f0) ** 2)):.2f}" for q, m in dik.items() if q != "hepsi"))
    print("\n".join(sat))
    open(os.path.join(KOK, "asama9", "gem15_sinama.txt"), "w", encoding="utf-8").write("\n".join(sat) + "\n")


if __name__ == "__main__":
    dict(indir=indir, sina=sina)[sys.argv[1]]()
