r"""Asama 10c: tasinan hacmin hata payi (protokol asama10\OKUBENI.txt 5). Yuzey takimi asama9\g15.
Kullanim: python a10c_hacim.py hazir    -> asama10\hacim\hazir.npz; tam veriyle kurulan U'nun a9a yuzeyiyle ayniligi
          python a10c_hacim.py disk     -> diskler.npz (tohum 1: 300, tohum 2: 100, tohum 3: 100 disk; cikarilan platoda tahmin - gercek)
          python a10c_hacim.py hesap    -> hata modeli, kalibrasyon, 1 000 yuzey, yapisal secenekler: ozet.txt, hacim.json, hata.png"""
import json
import os
import sys
from multiprocessing import Pool

os.environ["YE_G15"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from a1c_plato import egilim, egilim_uydur
from ortak import KOK

X0, Y0, DX, R, C = 645997.0, 4297190.0, 20.0, 3400, 2290
A7, G15, CIK = os.path.join(KOK, "asama7"), os.path.join(KOK, "asama9", "g15"), os.path.join(KOK, "asama10", "hacim")
r5, c5 = R // 5, C // 5
XQ, YQ = np.meshgrid(X0 + (np.arange(c5) + .5) * 100, Y0 - (np.arange(r5) + .5) * 100)
n5 = lambda a: a.reshape(r5, 5, c5, 5).sum((1, 3))


def e5(pe, pn, pz, t):
    """a8c'nin E2'si, 100 m hucre merkezlerinde"""
    q = np.c_[XQ.ravel(), YQ.ravel()]
    r = pz - egilim(t, pe, pn)
    d, j = cKDTree(np.c_[pe, pn]).query(q, k=24, distance_upper_bound=3000)
    ok = np.isfinite(d)
    w = np.where(ok, 1 / np.maximum(d, 10.) ** 2, 0)
    art = (w * np.where(ok, r[np.minimum(j, len(r) - 1)], 0)).sum(1) / (w.sum(1) + 1 / 3000. ** 2)
    return (egilim(t, q[:, 0], q[:, 1]) + art).reshape(r5, c5)


def u_kur(E5, wp, h):
    """a9a'nin U'su, 100 m: plato agirligi wp (hucredeki plato payi), h: hazir (gk, wk, vk)"""
    w0, v0 = wp.copy(), wp * E5
    es = ndi.gaussian_filter(h["gk"] * E5, 10) / np.maximum(ndi.gaussian_filter(h["gk"], 10), 1e-9)
    w0 += .06 * h["gk"]
    v0 += .06 * h["gk"] * es
    w1, v1 = w0 + h["wk"], v0 + h["vk"]
    U = None
    for sg in (120, 80, 50, 30, 18, 10, 6, 3, 1.5):
        w, v = (ndi.gaussian_filter(k, sg, mode="nearest") for k in ((w1, v1) if sg >= 18 else (w0, v0)))
        nc = v / np.maximum(w, 1e-12)
        g = np.clip(w / (.012 if sg > 12 else .08), 0, 1)
        g = g * g * (3 - 2 * g)
        U = nc if U is None else g * nc + (1 - g) * U
    return ndi.gaussian_filter(U, 2, mode="nearest")


def u20(U):
    I, J = np.meshgrid((np.arange(R) - 2) / 5, (np.arange(C) - 2) / 5, indexing="ij")
    return ndi.map_coordinates(U, [I, J], order=1, mode="nearest")


def hazir():
    os.makedirs(CIK, exist_ok=True)
    d, g9 = np.load(os.path.join(G15, "girdi20.npz")), np.load(os.path.join(G15, "girdi9.npz"))
    Z = np.load(os.path.join(G15, "kare", "z_00.npy")).astype(float)
    E2, gv, gr = d["E2"].astype(float), d["guven"], g9["graben"]
    T2, T3, SR = (d[k].astype(float) for k in ("T2", "T3", "SERT"))
    XX, YY = np.meshgrid(X0 + (np.arange(C) + .5) * DX, Y0 - (np.arange(R) + .5) * DX)
    lav = np.isfinite(np.where(SR == -np.inf, 0, SR))
    # a9a: guven disindaki doruklar (plato kalintisindan bagimsiz)
    n, px, py, pz = 150, [], [], []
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
    px, py, pz = map(np.array, (px, py, pz))
    yum, kz = np.isfinite(T3) & ~gv & ~lav & ~gr, np.isfinite(T2) & ~gv
    uz = np.clip(ndi.distance_transform_edt(~gv) * DX / 3000, 0, 1)
    ic, jc = ((Y0 - py) / DX).astype(int), ((px - X0) / DX).astype(int)
    ek = np.where((yum & ~kz)[ic, jc], 45.0, 0.0)
    ar = np.load(os.path.join(G15, "kare", "a_00.npy")).astype(float) / 20
    nr, nc_ = np.nonzero(ar > 9.9)
    dn, jn = cKDTree(np.c_[XX[nr, nc_], YY[nr, nc_]]).query(np.c_[px, py])
    yk = Z[nr, nc_][jn] + 259
    b_ = np.clip((7000 - dn) / 3000, 0, 1)
    pz = np.where(b_ > 0, np.maximum(pz + ek, yk * b_ + (pz + ek) * (1 - b_)) - ek, pz)
    ag = np.where((b_ > .3) | kz[ic, jc], 1.0, .02)
    wk, vk = np.zeros((r5, c5)), np.zeros((r5, c5))
    for a, b, h, u in zip(ic // 5, jc // 5, pz + ek, uz[ic, jc] * ag):
        wk[a, b] += 60 * u
        vk[a, b] += 60 * u * h
    # kapak ve egilim noktalari (a7b zarf)
    g7 = json.load(open(os.path.join(A7, "izgara.json")))
    y7 = np.load(os.path.join(A7, "yuzey10.npz"))
    simge = {int(k): v[0] for k, v in json.load(open(os.path.join(A7, "birim.json"), encoding="utf-8")).items()}
    Z7, B7 = y7["Z"], y7["B"]
    mn, mx = ndi.minimum_filter(Z7, 201), ndi.maximum_filter(Z7, 201)
    ust = (y7["egim"] < 8) & ((Z7 - mn) / np.maximum(mx - mn, 1) >= .75)
    bir = lambda k: np.isin(B7, [i for i, s in simge.items() if s in k])
    ks = ust & bir({"plp"})
    kap = np.load(os.path.join(A7, "zarf50.npz"))["kapak"]
    nk = lambda q: (g7["x0"] + (np.nonzero(q[::3, ::3])[1] * 3 + .5) * 10, g7["y0"] - (np.nonzero(q[::3, ::3])[0] * 3 + .5) * 10, Z7[::3, ::3][q[::3, ::3]].astype(float))
    te, tn, tz = nk(ks)
    k = tn < 4274000
    te, tn, tz = te[k], tn[k], tz[k]
    pe, pn, pzk = nk(kap)
    sinif1 = bir({"plp", "m3pl"})[::3, ::3][kap[::3, ::3]]
    gk = n5((gv & ~lav & ~gr).astype(float)) / 25
    taban = gv & ~lav & ~gr
    pla = {e: taban & (np.abs(Z - E2) <= e) for e in (10, 15, 25)}
    w_ = {e: n5(v.astype(float)) / 25 for e, v in pla.items()}
    zp = n5(np.where(pla[15], Z, 0)) / np.maximum(n5(pla[15].astype(float)), 1)
    t = egilim_uydur(te, tn, tz)
    E5 = e5(pe, pn, pzk, t)
    h = dict(gk=gk, wk=wk, vk=vk)
    U = u_kur(E5, w_[15], h)
    S = np.where(gr, Z, np.maximum(u20(U), Z))
    m = gv & d["talep"]
    f = (S - g9["S0"])[m]
    print("a9a S0 ile fark (guven ve harita): ortanca %.3f, p99 mutlak %.2f, maks %.2f m; hacim %.3f / %.3f km3" % (np.median(f), np.percentile(np.abs(f), 99), np.abs(f).max(), (S - Z)[m].sum() * 4e-7, (g9["S0"] - Z)[m].sum() * 4e-7))
    np.savez_compressed(os.path.join(CIK, "hazir.npz"), te=te, tn=tn, tz=tz, pe=pe, pn=pn, pz=pzk, sinif1=sinif1, w10=w_[10], w15=w_[15], w25=w_[25], zp=zp, E5=E5, U=U, m5=n5(m.astype(float)) / 25, **h)


H = {}


def bas():
    H.update(np.load(os.path.join(CIK, "hazir.npz")))


def tek_disk(a):
    no, tohum, e, n, r = a
    ick = np.hypot(H["pe"] - e, H["pn"] - n) > r
    ict = np.hypot(H["te"] - e, H["tn"] - n) > r
    t = egilim_uydur(H["te"][ict], H["tn"][ict], H["tz"][ict])
    ic = np.hypot(XQ - e, YQ - n) <= r + 71                        # hucrenin tamami disarida kalsin
    w = np.where(ic, 0, H["w15"])
    U = u_kur(e5(H["pe"][ick], H["pn"][ick], H["pz"][ick], t), w, H)
    d = ndi.distance_transform_edt(w < .5) * 100
    s = (np.hypot(XQ - e, YQ - n) <= r) & (H["w15"] >= .5)
    i, j = np.nonzero(s)
    return np.c_[np.full(len(i), no), np.full(len(i), tohum), np.full(len(i), r), i, j, (U - H["zp"])[s], (H["U"] - H["zp"])[s], d[s]]


def disk():
    bas()
    ad = np.argwhere((H["w15"] >= .5) & (H["m5"] >= .5))
    isler, no = [], 0
    for tohum, n in ((1, 75), (2, 25), (3, 25)):
        rg = np.random.default_rng(tohum)
        for r in (500, 1000, 2000, 3000):
            for i, j in ad[rg.choice(len(ad), n, replace=False)]:
                isler.append((no, tohum, XQ[i, j], YQ[i, j], r))
                no += 1
    with Pool(10, bas) as p:
        v = np.concatenate(p.map(tek_disk, isler, chunksize=5))
    np.savez_compressed(os.path.join(CIK, "diskler.npz"), v=v)
    print("disk", no, "hucre", len(v))


if __name__ == "__main__":
    if sys.argv[1] == "hesap":
        from a10c2_hesap import hesap
        hesap()
    else:
        dict(hazir=hazir, disk=disk)[sys.argv[1]]()
