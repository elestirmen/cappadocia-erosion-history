r"""Asama 9a: kazilmadan onceki yuzey S0 ve iki ilk drenaj (protokol asama9\OKUBENI.txt 0).
Cikti asama9\: girdi9.npz (S0, ZR, ZV, T1, T2, T3, SERT, graben, vadi_hat), eski_yuzey.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import a8b_model as m8
from a8c_kayac import C, DX, R, X0, Y0
from ortak import KOK

A8, A9 = os.path.join(KOK, "asama8"), os.path.join(KOK, "asama9")
G15 = os.path.join(KOK, "asama9", "g15")                          # GEM-15 + IHA yuzeyli takim: ortam degiskeni YE_G15=1
if os.environ.get("YE_G15"):
    A8 = A9 = G15


def main():
    d = np.load(os.path.join(A8, "girdi20.npz"))
    Z, E2, gv, st = (d[k] for k in ("Z", "E2", "guven", "durum"))
    Z, E2 = np.load(os.path.join(A8, "kare", "z_00.npy")).astype(float), E2.astype(float)
    T1, T2, T3, SR = (d[k].astype(float).copy() for k in ("T1", "T2", "T3", "SERT"))
    XX, YY = np.meshgrid(X0 + (np.arange(C) + .5) * DX, Y0 - (np.arange(R) + .5) * DX)
    lav = np.isfinite(np.where(SR == -np.inf, 0, SR))
    gy, gx = np.gradient(ndi.gaussian_filter(Z, 2), DX)
    eg = np.degrees(np.arctan(np.hypot(gx, gy)))
    # kapali ovalar: sabit cikislardan duz (< 4 derece) ve cikis kotundan en cok 90 m yuksek zeminle bagli alan
    tb = d["taban"]
    tohum = (st == 2) & (tb == 0)
    gr = np.zeros((R, C), bool)
    for r, c in zip(*np.nonzero(tohum)):
        a = (Z < Z[r, c] + 90) & (eg < 4)
        a[max(r - 5, 0):r + 6, max(c - 5, 0):c + 6] = True
        l, _ = ndi.label(a)
        gr |= l == l[r, c]
    gr = ndi.binary_closing(np.pad(gr, 12, mode="edge"), iterations=10)[12:-12, 12:-12] & ~gv
    print("kapali ova km2", gr.sum() * 4e-4)
    # guven disi: 6 km karelerin yuksek hucreleri (lav haric) + kapak kenari -> yumusak yuzey
    n = 150                                                        # 3 km adim, 6 km pencere
    px, py, pz = [], [], []
    for i in range(0, R, n):
        for j in range(0, C, n):
            w = np.s_[max(i - n // 2, 0):i + n + n // 2, max(j - n // 2, 0):j + n + n // 2]
            m = ~lav[w] & ~gr[w] & ~gv[w]
            if m.mean() < .1:
                continue
            v = np.where(m, Z[w], -1e4)
            h = np.percentile(v[m], 99)
            k = np.nonzero((v >= h).ravel())[0]
            px.append(XX[w].ravel()[k].mean()), py.append(YY[w].ravel()[k].mean()), pz.append(h)
    # tek, basamaksiz kapak ustu yuzeyi U: plato kalintilari (E2) + disarida doruklar; 100 m'de cok olcekli normallestirilmis evrisim
    plato = gv & (np.abs(Z - E2) <= 15) & ~lav & ~gr
    yum = np.isfinite(T3) & ~gv & ~lav & ~gr
    kz = np.isfinite(T2) & ~gv                                     # kuzey plp basamagi: kapak zaten orada
    n5 = lambda a: a.reshape(R // 5, 5, C // 5, 5).sum((1, 3))
    w0, v0 = n5(plato.astype(float)) / 25, n5(np.where(plato, E2, 0)) / 25
    wk, vk = np.zeros_like(w0), np.zeros_like(w0)
    uz = np.clip(ndi.distance_transform_edt(~gv) * DX / 3000, 0, 1)
    px, py, pz = map(np.array, (px, py, pz))
    ic, jc = ((Y0 - py) / DX).astype(int), ((px - X0) / DX).astype(int)
    ek = np.where((yum & ~kz)[ic, jc], 45.0, 0.0)
    # Kizilirmak boyu: eski yuzey T0 sekisinin (bugunku yatak + 214 m) altinda olamaz; + 45 m
    ar = np.load(os.path.join(A8, "kare", "a_00.npy")).astype(float) / 20
    nr, nc_ = np.nonzero(ar > 9.9)
    dn, jn = cKDTree(np.c_[XX[nr, nc_], YY[nr, nc_]]).query(np.c_[px, py])
    yk = Z[nr, nc_][jn] + 259
    b_ = np.clip((7000 - dn) / 3000, 0, 1)
    pz = np.where(b_ > 0, np.maximum(pz + ek, yk * b_ + (pz + ek) * (1 - b_)) - ek, pz)
    # kapak duzeyi bilinen alanin asinmis yeri: E2'nin 1 km'de yumusatilmisi, dusuk agirlikla
    gk = n5((gv & ~lav & ~gr).astype(float)) / 25
    es = ndi.gaussian_filter(n5(np.where(gv & ~lav & ~gr, E2, 0)) / 25, 10) / np.maximum(ndi.gaussian_filter(gk, 10), 1e-9)
    w0 += .06 * gk
    v0 += .06 * gk * es
    ag = np.where((b_ > .3) | kz[ic, jc], 1.0, .02)                # asinmis doruklar yalniz alt sinir: agirligi cok dusuk
    for a, b, h, u in zip(ic // 5, jc // 5, pz + ek, uz[ic, jc] * ag):
        wk[a, b] += 60 * u                                        # doruk noktasi 3 x 3 km'yi temsil eder; yalniz genis olcekte
        vk[a, b] += 60 * u * h
    U = None
    w1, v1 = w0 + wk, v0 + vk
    for sg in (120, 80, 50, 30, 18, 10, 6, 3, 1.5):
        w, v = (ndi.gaussian_filter(k, sg, mode="nearest") for k in ((w1, v1) if sg >= 18 else (w0, v0)))
        nc = v / np.maximum(w, 1e-12)
        g = np.clip(w / (.012 if sg > 12 else .08), 0, 1)
        g = g * g * (3 - 2 * g)
        U = nc if U is None else g * nc + (1 - g) * U
    U = ndi.gaussian_filter(U, 2, mode="nearest")
    I, J = np.meshgrid((np.arange(R) - 2) / 5, (np.arange(C) - 2) / 5, indexing="ij")
    U = ndi.map_coordinates(U, [I, J], order=1, mode="nearest")
    print("U - E2 (guven, asinmis) ortanca, mutlak ortanca, p95:", np.median((U - E2)[gv & ~plato]).round(1), np.median(np.abs(U - E2)[gv & ~plato]).round(1), np.percentile(np.abs(U - E2)[gv & ~plato], 95).round(1),
          "| plato mutlak p95", np.percentile(np.abs(U - E2)[plato], 95).round(1))
    # vadide aciga cikmis lav / derinlik kayasi (yuzeyden > 30 m alcak): o zaman gomuluydu; ustu ortu, bugunku yuzeyi alt birim sayilir
    gom = lav & (ndi.gaussian_filter(U - Z, 5) > 30) & ~gr
    print("gomulu lav km2", gom.sum() * 4e-4)
    SR[gom] = np.inf
    lav = lav & ~gom
    T3[gom] = np.minimum(np.where(np.isfinite(T3), T3, Z), U - 46)[gom]
    a = gv & ~gom
    T3[a] = np.where(np.abs(T3 - (E2 - 277)) < 1, U - 277, T3)[a]  # Kavak / Zelve istisnasi (T3 daha derin) oldugu gibi
    a = gv | gom | (np.isfinite(T3) & ~gr)
    T1[a], T2[a] = (U - 22)[a], (U - 45)[a]
    T3 = np.where(a, np.minimum(T3, U - 46), T3)
    S0 = np.where(gr, Z, np.maximum(U, Z))
    # bugunku drenaj
    md = m8.Model(Z, st, DX, d["T1"], d["T2"], d["T3"], d["SERT"], A0=d["A0"], cukurlu=True)
    md.akis()
    m8.kayac(md.z, md.T1, md.T2, md.T3, md.SERT, md.kod)
    m8.akarsu(md.z.copy(), md.rec, md.L, md.sira, md.A, md.A0, md.kod, m8.Ks, 1.0)
    A = md.A.reshape(R, C)
    nehir = A > 8e9
    ol = np.where(A >= 1e5, np.clip(5 + 25 * (np.log10(np.maximum(A, 1)) - 5) / 4, 5, 30), 0)
    ol = ndi.maximum_filter(ol, 3)
    olN = np.where(ndi.maximum_filter(nehir, 5), 30.0, 0.0)
    rg = np.random.default_rng(1)
    g = ndi.gaussian_filter(rg.normal(size=(R, C)), 100 / DX / 2)
    g /= g.std()
    sab = lav | gr | (st != 1)
    ZR = S0 + np.where(sab, 0, g) - np.where(sab, 0, olN)
    ZV = S0 + np.where(sab, 0, .3 * g) - np.where(sab, 0, np.maximum(ol, olN))
    p = sum(q * (lambda a: a / a.std())(ndi.gaussian_filter(rg.normal(size=(R, C)), s)) for q, s in ((1.2, 2.5), (2., 7), (3., 20), (4., 50)))
    # sayfa kosusu: cok olcekli puruz + yayvan ilk vadiler (derinlik ayni; yamac 7 derece, dipten yukari; hat kirigi yumusatilir)
    v = np.maximum(np.where(A >= 1e5, np.clip(5 + 25 * (np.log10(np.maximum(A, 1)) - 5) / 4, 5, 30), 0), olN)
    for _ in range(14):
        e = np.pad(v, 1, mode="edge")
        v = np.maximum.reduce([v, *(e[1 + a:R + 1 + a, 1 + b:C + 1 + b] - .12 * DX * np.hypot(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)])
    v = np.maximum(ndi.gaussian_filter(v, 1.5), 0)
    ZP = S0 + np.where(sab, 0, p) - np.where(sab, 0, v)
    ZR, ZV, ZP = (np.where(gr, Z, k) for k in (ZR, ZV, ZP))
    f = S0 - Z
    bas = np.maximum(np.abs(np.diff(S0, axis=0, prepend=S0[:1])), np.abs(np.diff(S0, axis=1, prepend=S0[:, :1])))
    kn_ = gv ^ ndi.binary_dilation(gv)
    print("guven kenarinda basamak m: p50 p95 maks", np.percentile(bas[kn_], (50, 95, 100)).round(1), "| guven ici p99.9", np.percentile(bas[gv], 99.9).round(1))
    t = d["talep"]
    print("S0 - bugun: guven ve harita ort", f[gv & t].mean().round(1), "| guven disi harita", f[~gv & t].mean().round(1))
    for ad, e, nn in (("Goreme", 659166, 4278759), ("Uchisar", 657185, 4277232), ("Akdag", 662500, 4281200), ("Urgup", 666394, 4277457), ("Avanos", 660926, 4286003),
                      ("bati cikisi", 646100, 4291280), ("Mustafapasa", 665223, 4272253), ("Karlik", 672500, 4270000), ("Soganli", 674000, 4245000), ("Nevsehir", 648828, 4276039)):
        r, c = int((Y0 - nn) / DX), int((e - X0) / DX)
        print(f"  {ad:12s} bugun {Z[r, c]:.0f}  S0 {S0[r, c]:.0f}")
    np.savez_compressed(os.path.join(A9, "girdi9.npz"), S0=S0.astype(np.float32), ZR=ZR.astype(np.float32), ZV=ZV.astype(np.float32), ZP=ZP.astype(np.float32), T1=T1.astype(np.float32),
                        T2=T2.astype(np.float32), T3=T3.astype(np.float32), SERT=SR.astype(np.float32), graben=gr, A=A.astype(np.float32))
    ls = LightSource(315, 40)
    plt.imsave(os.path.join(A9, "eski_yuzey_yakin.png"), ls.hillshade(S0[900:2400, 300:2000], vert_exag=3, dx=20, dy=20), cmap="gray")
    fig, ax = plt.subplots(1, 3, figsize=(24, 12), constrained_layout=True)
    for a_, z, b in zip(ax, (Z, S0, ZV), ("bugün", "eski yüzey S0", "S0 + bugünkü vadi çizgileri")):
        a_.imshow(ls.shade(z[::3, ::3], cmap=plt.cm.terrain, vert_exag=2, dx=60, dy=60, blend_mode="soft", vmin=850, vmax=1800))
        a_.contour(t[::3, ::3], [.5], colors="k", linewidths=.8)
        a_.contour(gv[::3, ::3], [.5], colors="r", linewidths=.5)
        a_.set_title(b)
    fig.savefig(os.path.join(A9, "eski_yuzey.png"), dpi=60)


if __name__ == "__main__":
    main()
