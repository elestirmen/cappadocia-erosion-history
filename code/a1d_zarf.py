r"""Asama 1d: Kizilkaya kapak zarfi, asinma derinligi D ve guven sinifi.

Uc zarf (kapak noktalarindan, a1c):
  E1 dogrusal: noktalarin (30 m seyreltilmis) Delaunay dogrusal ara degerlemesi, 200 m Gauss.
  E2 egilim + artik: saglam ikinci derece egilim + artiklarin ters uzaklik agirlikli ara degerlemesi
     (en yakin 24 nokta, us 2, 3 km icinde; uzakta egilime doner). ANA ZARF.
  E3 ust: 1 km yaricapta kapak noktalarinin en yuksegi, en yakin komsu ile doldurma, 300 m Gauss.
Zarf en az bugunku yuzey kadar (E = max(E, Z)); Z - E2 > 20 m olan yerler "zarf ustu" (volkan kubbesi vb.).
D = E - Z. Guven: en yakin kapak noktasina <= 1 km = 2 (iyi), 1-3 km = 1 (orta), > 3 km ya da zarf ustu = 0.
Ikincil olcu D_yerel (jeofizik rolyef, Small ve Anderson 1998): 1 km yaricapta en yuksek, 500 m Gauss, eksi Z.

Cikti asama1\zarf\: zarf10.npz (E1 E2 E3 D1 D2 D3 Dmin Dmax guven dK D_yerel), D2.tif, guven.tif, ozet.txt
"""
import json
import os

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from ortak import KOK
from a1c_plato import egilim

A1 = os.path.join(KOK, "asama1")
CIK = os.path.join(A1, "zarf")


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def main():
    os.makedirs(CIK, exist_ok=True)
    g = json.load(open(os.path.join(A1, "izgara.json")))
    Z = np.load(os.path.join(A1, "yuzey10.npz"))["Z"]
    K = np.load(os.path.join(A1, "plato", "kapak_nokta.npy"))
    t = json.load(open(os.path.join(A1, "plato", "egilim.json")))
    R, C = Z.shape
    xs = g["x0"] + (np.arange(C) + 0.5) * 10
    ys = g["y0"] - (np.arange(R) + 0.5) * 10
    EE, NN = np.meshgrid(xs, ys)
    T = egilim(t, EE, NN).astype(np.float32)
    Kp = K > 0
    # noktalar (30 m seyreltme)
    sub = np.zeros_like(Kp)
    sub[::3, ::3] = True
    pm = Kp & sub
    pe, pn, pz = EE[pm], NN[pm], Z[pm]
    print("kapak noktasi (30 m)", pm.sum())
    # E1
    f = LinearNDInterpolator(np.c_[pe, pn], pz)
    E1 = np.full(Z.shape, np.nan, np.float32)
    for i0 in range(0, R, 400):
        E1[i0:i0 + 400] = f(EE[i0:i0 + 400], NN[i0:i0 + 400])
    ic = np.isfinite(E1)
    E1s = ndi.gaussian_filter(np.where(ic, E1, T), 20)
    E1 = np.where(ic, E1s, np.nan).astype(np.float32)
    # E2
    r = pz - egilim(t, pe, pn)
    agac = cKDTree(np.c_[pe, pn])
    E2 = np.empty(Z.shape, np.float32)
    for i0 in range(0, R, 200):
        q = np.c_[EE[i0:i0 + 200].ravel(), NN[i0:i0 + 200].ravel()]
        d, j = agac.query(q, k=24, distance_upper_bound=3000)
        ok = np.isfinite(d)
        w = np.where(ok, 1.0 / np.maximum(d, 10.0) ** 2, 0.0)
        rr = np.where(ok, r[np.minimum(j, len(r) - 1)], 0.0)
        ws = w.sum(1)
        # 3 km disinda egilime yumusak donus: agirlik toplamina sabit bir "egilim agirligi" eklenir
        w0 = 1.0 / 3000.0 ** 2
        art = (w * rr).sum(1) / (ws + w0)
        E2[i0:i0 + 200] = (T[i0:i0 + 200].ravel() + art).reshape(-1, C)
    # E3
    zk = np.where(Kp, Z, -np.inf)
    mx = ndi.maximum_filter(zk, footprint=disk(100))
    var = np.isfinite(mx)
    idx = ndi.distance_transform_edt(~var, return_distances=False, return_indices=True)
    E3 = ndi.gaussian_filter(mx[tuple(idx)], 30).astype(np.float32)
    dK = (ndi.distance_transform_edt(~Kp) * 10).astype(np.float32)
    zust = (Z - E2) > 20
    out = {}
    for ad, E in (("1", E1), ("2", E2), ("3", E3)):
        Ec = np.where(np.isfinite(E), np.maximum(E, Z), np.nan)
        out["E" + ad] = Ec.astype(np.float32)
        out["D" + ad] = (Ec - Z).astype(np.float32)
    Ds = np.stack([out["D1"], out["D2"], out["D3"]])
    out["Dmin"] = np.nanmin(Ds, 0).astype(np.float32)
    out["Dmax"] = np.nanmax(Ds, 0).astype(np.float32)
    guven = np.where(dK <= 1000, 2, np.where(dK <= 3000, 1, 0)).astype(np.uint8)
    guven[zust | ~np.isfinite(Z)] = 0
    out["guven"] = guven
    out["dK"] = dK
    Zf = np.where(np.isfinite(Z), Z, np.nanmin(Z))
    Ey = ndi.gaussian_filter(ndi.maximum_filter(Zf, footprint=disk(100)), 50)
    out["D_yerel"] = np.where(np.isfinite(Z), np.maximum(Ey - Z, 0), np.nan).astype(np.float32)
    np.savez_compressed(os.path.join(CIK, "zarf10.npz"), **out)
    tr = from_origin(g["x0"], g["y0"], 10, 10)
    for ad, a, dt in (("D2", out["D2"], "float32"), ("guven", guven, "uint8")):
        with rasterio.open(os.path.join(CIK, ad + ".tif"), "w", driver="GTiff", height=R, width=C, count=1, dtype=dt,
                           crs="EPSG:32636", transform=tr, compress="deflate",
                           nodata=np.nan if dt == "float32" else None) as d:
            d.write(a.astype(dt), 1)
    # ozet
    kay = np.load(os.path.join(A1, "yuzey10.npz"))["kaynak"]
    iha = kay == 1
    sat = []
    for gv, ad in ((2, "iyi (<= 1 km)"), (1, "orta (1-3 km)"), (0, "bilinmiyor")):
        m = (guven == gv) & np.isfinite(Z)
        sat.append(f"guven {ad}: tum alan {m.sum() / 1e4:.1f} km2, IHA kapsamasi {(m & iha).sum() / 1e4:.1f} km2")
    sat.append(f"zarf ustu (Z - E2 > 20 m), kapak noktasina 3 km icinde: {(zust & (dK <= 3000)).sum() / 1e4:.2f} km2 "
               f"(tum genisletilmis alanda {zust.sum() / 1e4:.1f} km2; uzak egilim tasimasi)")
    m = (guven > 0) & iha
    for ad in ("D1", "D2", "D3"):
        v = out[ad][m]
        sat.append(f"{ad} IHA + guven>0: p10/p50/p90 " + " / ".join(f"{x:.0f}" for x in np.nanpercentile(v, [10, 50, 90])))
    w = (out["Dmax"] - out["Dmin"])[m]
    sat.append("zarf genisligi Dmax - Dmin (IHA + guven>0): p50/p90 " + " / ".join(f"{x:.1f}" for x in np.nanpercentile(w, [50, 90])))
    v = (out["E2"] - out["E1"])[m & np.isfinite(out["E1"])]
    sat.append("E2 - E1: p5/p50/p95 " + " / ".join(f"{x:.1f}" for x in np.nanpercentile(v, [5, 50, 95])))
    v = (out["E3"] - out["E2"])[m]
    sat.append("E3 - E2: p5/p50/p95 " + " / ".join(f"{x:.1f}" for x in np.nanpercentile(v, [5, 50, 95])))
    open(os.path.join(CIK, "ozet.txt"), "w", encoding="utf-8").write("\n".join(sat) + "\n")
    print("\n".join(sat))


if __name__ == "__main__":
    main()
