r"""Asama 8c: genis alan 20 m girdi yuzeyi, kayac sinirlari ve kenar kosullari (protokol asama8\OKUBENI.txt 0).

Cikti asama8\: girdi20.npz (Z, T1, T2, T3, SERT, durum, taban, A0, mta, sayin, guven, talep, vadi), izgara.json, cikislar.txt,
kayac_bugun.png (bugunku yuzeyde kayac sinifi; denetim)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource, ListedColormap
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import a1b_jeoloji_harita as s8
import a8b_model as m8
from a1a_yuzey import GLO
from a1c_plato import egilim
from a7a_genis_yuzey import mta
from a7b_sinama import zarf
from ortak import KOK

A7, A8 = os.path.join(KOK, "asama7"), os.path.join(KOK, "asama8")
X0, Y0, DX, R, C = 645997.0, 4297190.0, 20.0, 3400, 2290
YUM_M, SERT_D, SERT_L = {"m3p", "m3plp", "Qp"}, {"m3a", "m3q", "Qa", "?5", "?5-6", "mr"}, {"m3b", "m2b"}
YUM_S, ALT_S = {"Kavak", "Zelve", "Cemilkoy", "Sarimadentepe"}, {"Cokek uyesi", "Damsa lavi", "Yesilhisar formasyonu"}
KIZIL_A = 1.6e10


def yuzey():
    """GLO-30 10 m bilinear -> 20 m ortalama; IHA'li yer asama6 girdi20 (senaryo D ile ayni yuzey)."""
    src = [rasterio.open(f) for f in GLO]
    mos, mtr = merge(src)
    crs = src[0].crs
    [s.close() for s in src]
    Z = np.empty((R * 2, C * 2), np.float32)
    reproject(mos[0], Z, src_transform=mtr, src_crs=crs, dst_transform=from_origin(X0, Y0, 10, 10), dst_crs="EPSG:32636",
              resampling=Resampling.bilinear)
    Z = Z.reshape(R, 2, C, 2).mean((1, 3)).astype(float)
    g = np.load(os.path.join(KOK, "asama6", "girdi20.npz"))
    r0, c0 = int(round((Y0 - float(g["y0"])) / DX)), int(round((float(g["x0"]) - X0) / DX))
    a = g["Z"]
    b = Z[r0:r0 + a.shape[0], c0:c0 + a.shape[1]]
    print("asama6 yuzeyiyle fark (GLO kismi dahil): ortanca", float(np.median(a - b)), "p99 mutlak", float(np.percentile(np.abs(a - b), 99)))
    b[:] = np.where(np.isfinite(a), a, b)
    return Z


def sayin():
    """Sayin 2008 Sekil 3.1'in butunu, 20 m izgarada (a1b'nin konumlandirmasi)."""
    img = s8.goruntu()
    cE, cN, _ = s8.afin()
    kod, _ = s8.siniflandir(img)
    m = Image.new("L", (img.shape[1], img.shape[0]), 0)
    ImageDraw.Draw(m).polygon(s8.CERCEVE, fill=1)
    kod[~ndi.binary_erosion(np.asarray(m).astype(bool), iterations=2)] = 0
    XX, YY = np.meshgrid(X0 + (np.arange(C) + .5) * DX, Y0 - (np.arange(R) + .5) * DX)
    Mi = np.linalg.inv(np.array([[cE[0], cE[1]], [cN[0], cN[1]]]))
    a, b = XX - s8.KAYDIRMA_E - cE[2], YY - s8.KAYDIRMA_N - cN[2]
    pi, pj = np.round(Mi[0, 0] * a + Mi[0, 1] * b).astype(int), np.round(Mi[1, 0] * a + Mi[1, 1] * b).astype(int)
    ic = (pi >= 0) & (pi < kod.shape[1]) & (pj >= 0) & (pj < kod.shape[0])
    B = np.zeros((R, C), np.uint8)
    B[ic] = kod[pj[ic], pi[ic]]
    return B, {k: ad for k, ad, _ in s8.LEJANT}


def main():
    os.makedirs(A8, exist_ok=True)
    Z = yuzey()
    XX, YY = np.meshgrid(X0 + (np.arange(C) + .5) * DX, Y0 - (np.arange(R) + .5) * DX)
    tr = from_origin(X0, Y0, DX, DX)
    lit, sinir = mta()
    ad = sorted({s for s, _, _ in lit})
    M = rasterize([(g, ad.index(s) + 1) for s, _, g in lit], out_shape=(R, C), transform=tr, fill=0, dtype="uint8")
    talep = rasterize([(g, 1) for g in sinir], out_shape=(R, C), transform=tr, fill=0, dtype="uint8").astype(bool)
    mt = lambda k: np.isin(M, [ad.index(s) + 1 for s in k if s in ad])
    S, sl = sayin()
    sy = lambda k: np.isin(S, [i for i, a in sl.items() if a in k])
    print("Sayin kapsami km2", (S > 0).sum() * 4e-4)

    # kapak zarfi: asama7 noktalari, genis izgarada
    g7 = json.load(open(os.path.join(A7, "izgara.json")))
    y7 = np.load(os.path.join(A7, "yuzey10.npz"))
    simge = {int(k): v[0] for k, v in json.load(open(os.path.join(A7, "birim.json"), encoding="utf-8")).items()}
    _, _, kapak, t = zarf(g7, y7["Z"], y7["egim"], y7["B"], simge)
    ri, rj = np.nonzero(kapak[::3, ::3])
    pe, pn = g7["x0"] + (rj * 3 + .5) * 10, g7["y0"] - (ri * 3 + .5) * 10
    pz = y7["Z"][ri * 3, rj * 3]
    r = pz - egilim(t, pe, pn)
    q = np.c_[XX[2::5, 2::5].ravel(), YY[2::5, 2::5].ravel()]
    d, j = cKDTree(np.c_[pe, pn]).query(q, k=24, distance_upper_bound=3000, workers=-1)
    ok = np.isfinite(d)
    w = np.where(ok, 1 / np.maximum(d, 10.) ** 2, 0)
    art = (w * np.where(ok, r[np.minimum(j, len(r) - 1)], 0)).sum(1) / (w.sum(1) + 1 / 3000. ** 2)
    E5 = egilim(t, q[:, 0], q[:, 1]) + art
    sh = XX[2::5, 2::5].shape
    I, J = np.meshgrid((np.arange(R) - 2) / 5, (np.arange(C) - 2) / 5, indexing="ij")
    E2 = ndi.map_coordinates(E5.reshape(sh), [I, J], order=1, mode="nearest")
    dk = ndi.map_coordinates(np.where(np.isfinite(d[:, 0]), d[:, 0], 9999.).reshape(sh), [I, J], order=1, mode="nearest")
    T = egilim(t, XX, YY)
    # sert kayanin (lav, derinlik) ustune zarf kurulmaz; kenar payinda zarf yalniz yuksek platoda
    guven = (dk <= 3000) & (Z - E2 <= 60)
    guven |= ~talep & (np.abs(Z - T) <= 60)
    vadi = ndi.gaussian_filter(ndi.minimum_filter(Z, 151), 25) - 50.0

    inf = np.inf
    T1, T2, T3, SERT = (np.full((R, C), inf) for _ in range(4))
    yum = np.where(S > 0, sy(YUM_S) | (sy({"Kuvaterner cokelleri", "Alluvyon"}) & mt(YUM_M)), mt(YUM_M))
    yum &= ~(S > 0) | ~sy(ALT_S)
    T1[guven], T2[guven], T3[guven] = (E2 - 22)[guven], (E2 - 45)[guven], (E2 - 277)[guven]
    alt = guven & (Z < E2 - 277) & (S > 0) & sy(YUM_S)            # kapak altinda ama Kavak / Zelve: yumusak derine iner
    T3[alt] = np.minimum(T3, vadi)[alt]
    ac = ~guven & yum
    T3[ac] = vadi[ac]
    # kuzey plp basamagi
    gy, gx = np.gradient(ndi.gaussian_filter(Z, 1), DX)
    eg = np.degrees(np.arctan(np.hypot(gx, gy)))
    mn, mx = ndi.minimum_filter(Z, 101), ndi.maximum_filter(Z, 101)
    plp = mt({"plp"}) & ~guven
    duz = plp & (eg < 8) & ((Z - mn) / np.maximum(mx - mn, 1) >= .6)
    Ek = ndi.maximum_filter(np.where(duz, Z, -1e4), 51)
    kz = plp & (Ek > 0)
    T1[kz], T2[kz], T3[kz] = (Ek - 22)[kz], (Ek - 45)[kz], vadi[kz]
    # lavlar
    lav = mt(SERT_L) | sy({"Topuzdag lavi"})
    SERT[lav] = (Z - 60)[lav]
    SERT[mt(SERT_D)] = -inf
    SERT[~talep & ~guven & (Z > T + 60)] = -inf                    # kenar payinda platodan yuksek volkan kubbesi
    print("alan km2: kapak duzeni", guven.sum() * 4e-4, "| kuzey plp", kz.sum() * 4e-4, "| kapaksiz yumusak", (ac & ~kz).sum() * 4e-4,
          "| lav / derinlik", np.isfinite(np.where(SERT == -inf, 0, SERT)).sum() * 4e-4)

    # kenar: once butun kenar acik, buyuk cikislari bul
    st = np.ones((R, C), np.int8)
    st[0], st[-1], st[:, 0], st[:, -1] = 2, 2, 2, 2
    md = m8.Model(Z, st, DX, T1, T2, T3, SERT)
    md.akis()
    m8.kayac(md.z, md.T1, md.T2, md.T3, md.SERT, md.kod)
    m8.akarsu(md.z.copy(), md.rec, md.L, md.sira, md.A, md.A0, md.kod, m8.Ks, 1.0)
    A = md.A.reshape(R, C)
    kenar = np.zeros((R, C), bool)
    kenar[0], kenar[-1], kenar[:, 0], kenar[:, -1] = True, True, True, True
    # ayni vadinin komsu kenar hucreleri: 600 m icinde en buyugu
    aday = kenar & (A >= 5e6) & (A == ndi.maximum_filter(np.where(kenar, A, 0), 61))
    ds = np.full((R, C), 0, np.int8)
    ds[1:-1, 1:-1] = 1
    taban = np.zeros((R, C))
    sat = ["cikis: E, N, kot, drenaj km2, taban (m / milyon yil)"]
    # Kizilirmak girisi: kuzey kenari, kuzeydogu (Sentinel-2'de nehir E ~684 km'de giriyor; GLO-30'da 978 m). Oradaki kenar
    # hucreleri cikis degil giris: kuzey kenarinin E > 675 km kismi kapatilir, alan nehre katilir.
    kz_n = np.argmin(np.where((XX[0] > 682000) & (XX[0] < 686000), Z[0], inf))
    gir = (1, kz_n)
    aday[0, XX[0] > 675000] = False
    for i, k in zip(*np.nonzero(aday)):
        ds[i, k] = 2
        # Kizilirmak'a giden: kuzey ve bati kenari, kot < 1 150 m; dogu kenari Incesu - Yesilhisar ovasina (1 064-1 122 m)
        h = 50e-6 if (Z[i, k] < 1150 and k < C - 1) else 0.0
        taban[i, k] = h
        sat.append(f"  {XX[i, k]:.0f} {YY[i, k]:.0f}  {Z[i, k]:.0f} m  {A[i, k] / 1e6:.1f}  {h * 1e6:.0f}")
    A0 = np.where(ds > 0, DX * DX, 0.0)
    A0[gir] += KIZIL_A
    sat.append(f"Kizilirmak girisi (A0 ekli): E {XX[gir]:.0f} N {YY[gir]:.0f} kot {Z[gir]:.0f}")
    open(os.path.join(A8, "cikislar.txt"), "w", encoding="utf-8").write("\n".join(sat) + "\n")
    print("\n".join(sat))
    np.savez_compressed(os.path.join(A8, "girdi20.npz"), Z=Z.astype(np.float32), T1=T1.astype(np.float32), T2=T2.astype(np.float32),
                        T3=T3.astype(np.float32), SERT=SERT.astype(np.float32), durum=ds, taban=taban, A0=A0, mta=M, sayin=S,
                        guven=guven, talep=talep, vadi=vadi.astype(np.float32), E2=E2.astype(np.float32))
    json.dump({"x0": X0, "y0": Y0, "dx": DX, "R": R, "C": C, "mta": ad}, open(os.path.join(A8, "izgara.json"), "w", encoding="utf-8"), ensure_ascii=False)

    kod = md.kod.reshape(R, C)
    fig, ax = plt.subplots(1, 2, figsize=(18, 13), constrained_layout=True)
    ext = [X0 / 1e3, (X0 + C * DX) / 1e3, (Y0 - R * DX) / 1e3, Y0 / 1e3]
    hs = LightSource(315, 40).hillshade(Z[::2, ::2], vert_exag=2, dx=40, dy=40)
    for a in ax:
        a.imshow(hs, cmap="gray", extent=ext)
    ax[0].imshow(np.where(talep, kod, np.nan)[::2, ::2], cmap=ListedColormap(["#7a4b6e", "#c98b73", "#f0e2b6", "#b99a5b", "#4a5a78"]), vmin=-.5, vmax=4.5, alpha=.6, extent=ext, interpolation="nearest")
    ax[0].set_title("Bugünkü yüzeyde kayaç sınıfı: 0 Kızılkaya, 1 Gördeles-Tahar, 2 yumuşak, 3 alt, 4 lav ve derinlik")
    ax[1].imshow(np.log10(A)[::2, ::2], cmap="Blues", vmin=4, vmax=9, alpha=.7, extent=ext, interpolation="nearest")
    ax[1].set_title("Drenaj alanı (log10 m²)")
    fig.savefig(os.path.join(A8, "kayac_bugun.png"), dpi=75)


if __name__ == "__main__":
    main()
