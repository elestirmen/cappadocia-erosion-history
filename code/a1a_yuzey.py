r"""Asama 1a: genisletilmis 10 m yuzey (ortometrik, EGM2008 duzeyi).

Alan: IHA kapsamasinin dikdortgeni + her yonde 3 km (plato kalintilari kapsama disinda da zarfi belirler).
Izgara pilotla hizali (pilot x0 / y0'dan tam 300 hucre disari).
Kaynak: IHA bitkisiz yuzey (kaya-dusmesi yuzey_2m\bitkisiz_m4.tif, elipsoidal) 10 m ortalama, hucrenin
>= %50'si doluysa; yoksa Copernicus GLO-30 (EGM2008 ortometrik; balon-ruzgar\00_veri\glo30, iki pafta).
IHA elipsoidal -> ortometrik: duz ve IHA'ca tam kapli hucrelerde ortanca (IHA - GLO-30) farki cikarilir
(jeoit N + GLO-30 duzey farki birlikte; kaya-dusmesi 35.41 m kullanmisti).

Cikti asama1\: izgara.json, yuzey10.npz (Z ortometrik, kaynak 1 IHA / 2 GLO-30, egim derece, Zg GLO-30)
"""
import json
import os

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi

from ortak import KOK, KAYA_VERI

CIK = os.path.join(KOK, "asama1")
GLO = [r"E:\photogrametry\2026-Matrice-4E\balon-ruzgar\00_veri\glo30\Copernicus_DSM_COG_10_N38_00_E034_00_DEM.tif",
       r"E:\photogrametry\2026-Matrice-4E\balon-ruzgar\00_veri\glo30\Copernicus_DSM_COG_10_N38_00_E035_00_DEM.tif"]
K = 10.0
PAY = 300  # hucre (3 km)


def main():
    os.makedirs(CIK, exist_ok=True)
    with rasterio.open(os.path.join(KAYA_VERI, "yuzey_2m", "bitkisiz_m4.tif")) as s:
        a = s.read(1).astype(np.float32)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
        t = s.transform
    x0p, y0p = t.c, t.f
    r10, c10 = a.shape[0] // 5, a.shape[1] // 5
    b = a[:r10 * 5, :c10 * 5].reshape(r10, 5, c10, 5)
    f10 = np.isfinite(b).mean(axis=(1, 3))
    with np.errstate(all="ignore"):
        S10 = np.nanmean(b, axis=(1, 3))
    del a, b
    x0 = x0p - PAY * K
    y0 = y0p + PAY * K
    R, C = r10 + 2 * PAY, c10 + 2 * PAY
    tr = from_origin(x0, y0, K, K)
    kaynaklar = [rasterio.open(f) for f in GLO]
    mos, mtr = merge(kaynaklar)
    crs_src = kaynaklar[0].crs
    for s in kaynaklar:
        s.close()
    Zg = np.full((R, C), np.nan, np.float32)
    reproject(mos[0], Zg, src_transform=mtr, src_crs=crs_src, dst_transform=tr, dst_crs="EPSG:32636",
              resampling=Resampling.bilinear, src_nodata=-32767, dst_nodata=np.nan)
    U = np.full((R, C), np.nan, np.float32)
    F = np.zeros((R, C), np.float32)
    U[PAY:PAY + r10, PAY:PAY + c10] = S10
    F[PAY:PAY + r10, PAY:PAY + c10] = f10
    # duzey farki: duz (GLO-30 egimi < 3 derece), IHA tam kapli
    gy, gx = np.gradient(ndi.gaussian_filter(np.nan_to_num(Zg, nan=np.nanmean(Zg)), 2), K)
    eg_g = np.degrees(np.arctan(np.hypot(gx, gy)))
    m = (F > 0.99) & (eg_g < 3) & np.isfinite(Zg) & np.isfinite(U)
    fark = U[m] - Zg[m]
    N = float(np.median(fark))
    print(f"IHA - GLO-30 (duz, {m.sum()} hucre): ortanca {N:.2f} m, p25 {np.percentile(fark, 25):.2f}, "
          f"p75 {np.percentile(fark, 75):.2f}")
    Z = np.where(F >= 0.5, U - N, Zg).astype(np.float32)
    kay = np.where(F >= 0.5, 1, np.where(np.isfinite(Zg), 2, 0)).astype(np.uint8)
    # kucuk IHA bosluklarini GLO-30 doldurdu; egim 10 m (sigma 1 hucre yumusatma)
    Zs = ndi.gaussian_filter(np.where(np.isfinite(Z), Z, np.nanmean(Z)), 1)
    gy, gx = np.gradient(Zs, K)
    egim = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    egim[~np.isfinite(Z)] = np.nan
    np.savez_compressed(os.path.join(CIK, "yuzey10.npz"), Z=Z, kaynak=kay, egim=egim, Zg=Zg)
    json.dump({"x0": x0, "y0": y0, "k10": K, "R": R, "C": C, "pay_hucre": PAY, "N_iha_glo": round(N, 3),
               "aciklama": "Z ortometrik (EGM2008 duzeyi); IHA = elipsoidal - N_iha_glo"},
              open(os.path.join(CIK, "izgara.json"), "w"), indent=1)
    print("izgara", R, C, "IHA payi", round(float((kay == 1).mean()), 3))
    with rasterio.open(os.path.join(CIK, "yuzey10_Z.tif"), "w", driver="GTiff", height=R, width=C, count=1,
                       dtype="float32", crs="EPSG:32636", transform=tr, nodata=np.nan, compress="deflate") as d:
        d.write(Z, 1)


if __name__ == "__main__":
    main()
