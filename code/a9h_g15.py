r"""Asama 9h: GEM-15 + IHA yuzeyli takim (asama9\OKUBENI.txt 3-4).
python a9h_g15.py yuzey        -> asama9\g15\girdi20.npz (Z yeni; kayac sinirlari Asama 8), kare\z_00, a_00
python a9h_g15.py gelecek K4   -> asama9\g15\kare\z_XX, a_XX, kosu.csv (3 milyon yil)"""
import csv
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

import a8b_model as m8
from a8c_kayac import DX
from a9b_kosu import ESIK, KESIF, esikli
from ortak import KOK

A8, G15 = os.path.join(KOK, "asama8"), os.path.join(KOK, "asama9", "g15")


def yuzey():
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    from a8c_kayac import C, R, X0, Y0
    from b3_gem15 import IHA, gem, izgara
    d = dict(np.load(os.path.join(A8, "girdi20.npz")))
    Zo = np.load(os.path.join(A8, "kare", "z_00.npy")).astype(float)
    g = gem("dsm").astype(float)
    g += np.nanmedian(Zo - g)
    f = np.isfinite(g)
    # bosluk (su, dokusuz yuzey): GLO-30 + yakin farkin yumusagi
    a, w = ndi.gaussian_filter(np.where(f, g - Zo, 0), 8), ndi.gaussian_filter(f.astype(float), 8)
    Z = np.where(f, g, Zo + a / np.maximum(w, 1e-3) * np.clip(w * 4, 0, 1))
    i = izgara([IHA]).astype(float)
    i[(i < 500) | (i > 3000)] = np.nan
    with rasterio.open(IHA) as s:
        do = np.zeros((R, C), np.float32)
        h, v = s.height // 8, s.width // 8
        reproject((s.read(1, out_shape=(h, v)) > 500).astype(np.float32), do, src_transform=s.transform * s.transform.scale(s.width / v, s.height / h), src_crs=s.crs,
                  dst_transform=from_origin(X0, Y0, DX, DX), dst_crs="EPSG:32636", resampling=Resampling.average)
    m = np.isfinite(i) & (do > .99)
    i -= np.median((i - Z)[m])
    fk = i - Z
    sp = m & (np.abs(fk) > 25)                                     # IHA mozaiginin kenar hatasi
    m &= ~ndi.binary_dilation(sp, iterations=2)
    u = np.clip((ndi.distance_transform_edt(m) - 1) / 8, 0, 1)
    Z = np.where(m, Z + u * np.where(m, fk, 0), Z)
    tl = d["talep"]
    print("GEM bosluk", (~f).mean().round(4), "| IHA km2", m.sum() * 4e-4, "| yeni - eski (harita): RMS", np.sqrt(np.mean((Z - Zo)[tl] ** 2)).round(2), "p99", np.percentile(np.abs(Z - Zo)[tl], 99).round(1), "maks", np.abs(Z - Zo)[tl].max().round(1))
    d["Z"] = Z.astype(np.float32)
    s = np.isfinite(d["SERT"])
    d["SERT"] = np.where(s, Z - 60, d["SERT"]).astype(np.float32)
    os.makedirs(os.path.join(G15, "kare"), exist_ok=True)
    np.savez_compressed(os.path.join(G15, "girdi20.npz"), **d)
    kos("D", 0)


def kos(var, n=30):
    d = np.load(os.path.join(G15, "girdi20.npz"))
    if var != "D":
        m8.Ks = np.array(KESIF[var]) * m8.C0
        if var in ESIK:
            m8.akarsu = esikli(ESIK[var])
    cik = os.path.join(G15, "kare")
    md = m8.Model(d["Z"], d["durum"], DX, d["T1"], d["T2"], d["T3"], d["SERT"], taban=d["taban"], A0=d["A0"], ac=4000.0, doldur_her=25, cukurlu=True)
    tl, T2 = d["talep"], d["T2"].astype(float)
    kap = tl & np.isfinite(T2) & (d["SERT"] == np.inf)
    z0, sat, t0 = md.kare(), [], time.time()
    for i in range(n + 1):
        if i:
            for _ in range(100):
                md.adim()
        z = md.kare()
        md.akis()
        m8.kayac(md.z, md.T1, md.T2, md.T3, md.SERT, md.kod)
        m8.akarsu(md.z.copy(), md.rec, md.L, md.sira, md.A, md.A0, md.kod, m8.Ks, 1.0)
        np.save(os.path.join(cik, f"z_{i:02d}.npy"), z.astype(np.float32))
        np.save(os.path.join(cik, f"a_{i:02d}.npy"), np.clip(20 * np.log10(np.maximum(md.A, 1)), 0, 255).astype(np.uint8).reshape(z.shape))
        a = z0 - z
        sat.append(dict(t=i / 10, kornis_km2=round(float((kap & (z >= T2)).sum() * 4e-4), 2), alcalma_ort=round(float(a[tl].mean()), 2), alcalma_p95=round(float(np.percentile(a[tl], 95)), 1),
                        zmin=round(float(z[tl].min()), 1), hacim_km3=round(float(a[tl].sum() * 400 / 1e9), 2), nehir_en_alt=round(float(z[md.A.reshape(z.shape) > 8e9].min()), 1), cukur=md.ncukur, sure_s=round(time.time() - t0)))
        print(var, sat[-1], flush=True)
        if n:
            with open(os.path.join(G15, "kosu.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(sat[0]))
                w.writeheader()
                w.writerows(sat)
    assert np.isfinite(md.z).all()


if __name__ == "__main__":
    yuzey() if sys.argv[1] == "yuzey" else kos(sys.argv[2])
