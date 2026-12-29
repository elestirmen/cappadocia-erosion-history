"""Asama 10c devam: hata modeli, kalibrasyon, 1 000 hata yuzeyi, yapisal secenekler (a10c_hacim.py hesap ile cagrilir)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import curve_fit

from a10c_hacim import C, CIK, G15, R, XQ, YQ, c5, e5, egilim_uydur, r5, u20, u_kur
from a1d_zarf import disk as daire

SIN = np.array([0, 150, 300, 600, 1000, 1500, 2000, 3100.])
NUM = {1: "ana", 2: "kalibrasyon", 3: "ikinci kalibrasyon"}


def kutu(d):
    return np.clip(np.digitize(d, SIN) - 1, 0, len(SIN) - 2)


def model(v):
    """disk basina esit agirlikla: uzaklik kutusunda ortanca (yanlilik) ve RMS (yayilim); yayilim azalmaz"""
    no, e, b = v[:, 0].astype(int), v[:, 5], kutu(v[:, 7])
    x, bi, si, n = [], [], [], []
    for k in range(len(SIN) - 1):
        s = b == k
        dn = np.unique(no[s])
        if len(dn) < 10:
            continue
        w = 1 / np.bincount(no[s])[no[s]]
        o = np.argsort(e[s])
        c = np.cumsum(w[o])
        md = e[s][o][np.searchsorted(c, c[-1] / 2)]
        x.append(np.average(v[s, 7], weights=w)), bi.append(md), si.append(np.sqrt(np.average((e[s] - md) ** 2, weights=w))), n.append(len(dn))
    return np.array(x), np.array(bi), np.maximum.accumulate(si), n, np.array(si)


def ilinti(v, x, bi, si, rg):
    """disk ici ciftlerden normallestirilmis hatanin (ortalamasi cikarilmamis) ilintisi"""
    h, c, w = [], [], []
    for k in np.unique(v[:, 0]):
        a = v[v[:, 0] == k]
        if len(a) < 20:
            continue
        a = a[rg.choice(len(a), min(len(a), 250), replace=False)]
        u = (a[:, 5] - np.interp(a[:, 7], x, bi)) / np.interp(a[:, 7], x, si)
        i, j = np.triu_indices(len(a), 1)
        h.append(np.hypot(a[i, 3] - a[j, 3], a[i, 4] - a[j, 4]) * 100), c.append(u[i] * u[j]), w.append(np.full(len(i), 1 / len(i)))
    h, c, w = map(np.concatenate, (h, c, w))
    sn = np.array([90, 200, 400, 700, 1000, 1500, 2000, 3000, 4000])
    b = np.digitize(h, sn) - 1
    X = np.array([[np.average(h[b == k], weights=w[b == k]), np.average(c[b == k], weights=w[b == k])] for k in range(len(sn) - 1) if (b == k).sum() > 200])
    f = lambda q, s, L: s * np.exp(-q / L)
    p, _ = curve_fit(f, X[:, 0], X[:, 1], p0=(.8, 2000), bounds=([.05, 100], [1, 20000]))
    return X, float(p[0]), float(p[1])


def kapsam(v, x, bi, si, s0, L, kat, rg):
    """disk ortalamasi hatasinin %90 araliga dusme orani"""
    ic = []
    for k in np.unique(v[:, 0]):
        a = v[v[:, 0] == k]
        a = a[rg.choice(len(a), min(len(a), 400), replace=False)]
        s = np.interp(a[:, 7], x, si) * kat
        h = np.hypot(a[:, 3][:, None] - a[:, 3][None], a[:, 4][:, None] - a[:, 4][None]) * 100
        K = s[:, None] * s[None] * np.where(h == 0, 1, s0 * np.exp(-h / L))
        ic.append(abs((a[:, 5] - np.interp(a[:, 7], x, bi)).mean()) / np.sqrt(K.mean()))
    return np.array(ic)


def hesap():
    H = dict(np.load(os.path.join(CIK, "hazir.npz")))
    v = np.load(os.path.join(CIK, "diskler.npz"))["v"]
    rg = np.random.default_rng(11)
    ana, k2, k3 = (v[v[:, 1] == t] for t in (1, 2, 3))
    x, bi, si, nd, ham = model(ana)
    X, s0, L = ilinti(ana, x, bi, si, rg)
    sat = ["1. HATA MODELI (cikarilan platoda tahmin - gercek, m; ana 300 disk)", "   uzaklik m   disk   yanlilik   yayilim (tekduze artan)   ham RMS"]
    sat += [f"   {a:8.0f}  {n:5d}   {b:+7.1f}   {s:7.1f}   {h:7.1f}" for a, n, b, s, h in zip(x, nd, bi, si, ham)]
    sat.append(f"   ilinti: {s0:.2f} exp(-h / {L:.0f} m); kutular " + " ".join(f"{a:.0f}:{b:.2f}" for a, b in X))
    kat, durum = 1.0, ""
    u = kapsam(k2, x, bi, si, s0, L, 1.0, rg)
    o2 = float((u <= 1.645).mean())
    sat.append(f"2. KALIBRASYON: ikinci kumede disk ortalamasi %90 araliga {o2:.2f} oranla dusuyor (olmasi gereken 0,80-0,97)")
    if .80 <= o2 <= .97:
        durum = "kalibre"
    else:
        u1 = kapsam(ana, x, bi, si, s0, L, 1.0, rg)
        kat = float(np.percentile(u1, 90) / 1.645)
        o3 = float((kapsam(k3, x, bi, si, s0, L, kat, rg) <= 1.645).mean())
        durum = "kalibre (carpanla)" if .80 <= o3 <= .97 else "KALIBRE DEGIL"
        sat.append(f"   yayilim carpani {kat:.2f} (ana kumede 0,90'i veren); ucuncu kumede oran {o3:.2f}")
    sat.append("   HUKUM: " + durum)

    d, g9 = np.load(os.path.join(G15, "girdi20.npz")), np.load(os.path.join(G15, "girdi9.npz"))
    Z = np.load(os.path.join(G15, "kare", "z_00.npy")).astype(float)
    m = d["guven"] & d["talep"]
    kz = np.load(os.path.join(G15, "kuzey.npy"))
    YER = {"butun": m, "kuzey": m & kz, "guney": m & ~kz}
    U = u20(H["U"])
    d5 = ndi.distance_transform_edt(H["w15"] < .5) * 100
    B5, S5 = np.interp(d5, x, bi), np.interp(d5, x, si) * kat
    ii, jj = np.nonzero(m)
    q = (ii // 5) * c5 + jj // 5
    kn = kz[m]
    f0 = (U[m] - Z[m]).astype(np.float32)
    hac = lambda f: np.array([f.sum(), f[kn].sum(), f[~kn].sum()]) * 4e-7
    ham0, duz0 = hac(np.maximum(f0, 0)), hac(np.maximum(f0 - B5.ravel()[q].astype(np.float32), 0))
    # ilintili alan: ustel ilinti, dolgulu FFT
    ny, nx = 2 * r5, 2 * c5
    a, b = np.minimum(np.arange(ny), ny - np.arange(ny)), np.minimum(np.arange(nx), nx - np.arange(nx))
    F = np.sqrt(np.maximum(np.fft.rfft2(np.exp(-np.hypot(a[:, None], b[None]) * 100 / L)).real, 0))
    rg = np.random.default_rng(5)
    V, O = np.empty((1000, 3)), np.empty((1000, 3))
    alan = np.array([w.sum() * 4e-4 for w in YER.values()])
    for i in range(1000):
        g = np.fft.irfft2(np.fft.rfft2(rg.normal(size=(ny, nx))) * F, s=(ny, nx))[:r5, :c5]
        e = (np.sqrt(s0) * g + np.sqrt(1 - s0) * rg.normal(size=(r5, c5))) * S5 - B5
        V[i] = hac(np.maximum(f0 + (e.ravel()[q] + rg.normal(0, .5)).astype(np.float32), 0))
    O = V / alan * 1e3
    pr = lambda t: " / ".join(f"{k:.1f}" for k in np.percentile(t, (5, 50, 95)))
    sat.append("3. HACIM (km3) ve ortalama alcalma (m); %5 / ortanca / %95, 1 000 hata yuzeyi + ortak kayma N(0; 0,5 m)")
    js = dict(durum=durum, carpan=kat, uzaklik=x.tolist(), yanlilik=bi.tolist(), yayilim=si.tolist(), ilinti=[s0, L])
    for k, ad in enumerate(YER):
        sat.append(f"   {ad:6s} {alan[k]:.0f} km2 | merkez {ham0[k]:.2f}, yanlilik duzeltilmis {duz0[k]:.2f} | hacim {pr(V[:, k])} | alcalma {pr(O[:, k])} (merkez {ham0[k] / alan[k] * 1e3:.1f})")
        js[ad] = dict(alan=float(alan[k]), merkez=float(ham0[k]), duzeltilmis=float(duz0[k]), hacim=np.percentile(V[:, k], (5, 50, 95)).tolist(), alcalma=np.percentile(O[:, k], (5, 50, 95)).tolist(), alcalma_merkez=float(ham0[k] / alan[k] * 1e3))
    np.save(os.path.join(CIK, "cekilis.npy"), V)

    # yapisal secenekler (ayni alan)
    t = egilim_uydur(H["te"], H["tn"], H["tz"])
    ik = lambda E: ndi.map_coordinates(E, np.meshgrid((np.arange(R) - 2) / 5, (np.arange(C) - 2) / 5, indexing="ij"), order=1, mode="nearest")
    f = LinearNDInterpolator(np.c_[H["pe"], H["pn"]], H["pz"])(XQ, YQ)
    ic = np.isfinite(f)
    E1 = np.where(ic, ndi.gaussian_filter(np.where(ic, f, H["E5"]), 2), H["E5"])
    zk = np.full((r5, c5), -np.inf)
    pi, pj = ((YQ[0, 0] + 50 - H["pn"]) / 100).astype(int), ((H["pe"] - XQ[0, 0] + 50) / 100).astype(int)
    o = (pi >= 0) & (pi < r5) & (pj >= 0) & (pj < c5)
    np.maximum.at(zk, (pi[o], pj[o]), H["pz"][o])
    mx = ndi.maximum_filter(zk, footprint=daire(10))
    E3 = ndi.gaussian_filter(mx[tuple(ndi.distance_transform_edt(~np.isfinite(mx), return_distances=False, return_indices=True))], 3)
    s1 = H["sinif1"]
    E5b = e5(H["pe"][s1], H["pn"][s1], H["pz"][s1], t)
    SR8 = d["SERT"]
    gom = np.isfinite(SR8) | (SR8 == -np.inf)
    sec = {"U (merkez)": U, "E1 dogrusal": ik(E1), "E2 ters uzaklik": ik(H["E5"]), "E3 ust zarf": ik(E3), "U, plato esigi 10 m": ik(u_kur(H["E5"], H["w10"], H)), "U, plato esigi 25 m": ik(u_kur(H["E5"], H["w25"], H)),
           "U, kapak yalniz plp + m3pl": ik(u_kur(E5b, H["w15"], H))}
    T = {k: hac(np.maximum(s[m] - Z[m], 0)) for k, s in sec.items()}
    T["U, lav hic ortulmemisti"] = hac(np.where(gom[m], 0, np.maximum(f0, 0)))
    sat.append(f"4. YAPISAL SECENEKLER (ayni alan; km3 butun / kuzey / guney); guven icinde lav ve derinlik kayasi {(gom & m).sum() * 4e-4:.0f} km2")
    sat += [f"   {k:32s} {a[0]:6.2f} {a[1]:6.2f} {a[2]:6.2f}" for k, a in T.items()]
    Tm = np.array(list(T.values()))
    p = np.percentile(V, (5, 95), axis=0)
    for k, ad in enumerate(YER):
        js[ad]["yapisal"] = [float(Tm[:, k].min()), float(Tm[:, k].max())]
        gen = Tm[:, k].max() - Tm[:, k].min() > p[1, k] - p[0, k]
        js[ad]["verilecek"] = "yapisal" if gen else "%5-95"
        sat.append(f"   {ad:6s} yapisal {Tm[:, k].min():.1f}-{Tm[:, k].max():.1f}, %5-95 {p[0, k]:.1f}-{p[1, k]:.1f} -> makalede verilecek: {js[ad]['verilecek']}")
    js["secenek"] = {k: a.tolist() for k, a in T.items()}
    dk = ndi.distance_transform_edt(~_kap(H)) * DX_
    sat.append("5. GUVEN SINIRI (alan degisir; araliga girmez): sinir, km2, km3, ortalama alcalma m")
    for r in (1000, 2000, 3000):
        w = dk[m] <= r
        sat.append(f"   kapak noktasina <= {r} m: {w.sum() * 4e-4:.0f} km2, {np.maximum(f0, 0)[w].sum() * 4e-7:.1f} km3, {np.maximum(f0, 0)[w].mean():.1f} m")
    sat.append("6. HIZ (m / milyon yil; alcalma merkez): " + "; ".join(f"{ad} " + " / ".join(f"{js[ad]['alcalma_merkez'] / y:.0f}" for y in (2.7, 3.5, 5.2)) for ad in YER) + "  (2,7 / 3,5 / 5,2 milyon yil)")
    open(os.path.join(CIK, "ozet.txt"), "w", encoding="utf-8").write("\n".join(sat) + "\n")
    json.dump(js, open(os.path.join(CIK, "hacim.json"), "w"), indent=1)
    print("\n".join(sat))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    ax[0].plot(ana[:, 7] + rg.uniform(-40, 40, len(ana)), ana[:, 5], ".", ms=1, color="#9aa3ab")
    ax[0].plot(x, bi, "-", color="#1f4e79", lw=2, label="yanlılık"), ax[0].fill_between(x, bi - 1.645 * si * kat, bi + 1.645 * si * kat, color="#1f4e79", alpha=.18, label="%90 aralık")
    ax[0].set(xlabel="kalan en yakın platoya uzaklık (m)", ylabel="tahmin - gerçek (m)", ylim=(-80, 80)), ax[0].legend(frameon=False)
    ax[1].plot(X[:, 0], X[:, 1], "o", color="#1f4e79"), ax[1].plot(np.arange(0, 4000, 50), s0 * np.exp(-np.arange(0, 4000, 50) / L), "-", color="#1f4e79")
    ax[1].set(xlabel="iki nokta arası uzaklık (m)", ylabel="hatanın ilintisi", ylim=(0, 1))
    ax[2].hist(V[:, 0], 40, color="#c9b38c"), ax[2].axvline(ham0[0], color="k"), ax[2].set(xlabel="taşınan hacim (km³)", ylabel="çekiliş sayısı")
    for a_, a in T.items():
        ax[2].axvline(a[0], color="#a33", lw=.8, ls=":")
    fig.savefig(os.path.join(CIK, "hata.png"), dpi=90)


DX_ = 20.0


def _kap(H):
    k = np.zeros((R, C), bool)
    i, j = ((4297190.0 - H["pn"]) / 20).astype(int), ((H["pe"] - 645997.0) / 20).astype(int)
    o = (i >= 0) & (i < R) & (j >= 0) & (j < C)
    k[i[o], j[o]] = True
    return k
