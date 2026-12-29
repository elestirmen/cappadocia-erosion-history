r"""Asama 8b: senaryo D'nin numba surumu (genis alan icin hizli) + Damsa'da Landlab sonucuyla denetim.

Adim sirasi Asama 6 ile ayni: taban seviyesi, akis (D8), akarsu gucu (ortuk, n = 1), yayinim (4 komsu, baglanti ortalamasi),
(a) kayaca bagli alcalma, (b) kornis devrilmesi. Diziler kuzey yukari, satir 0 = kuzey.
durum: 0 kapali, 1 cekirdek, 2 sabit kotlu cikis (taban hizi ile alcalir).
Kayac dizileri (her dugum): T1 (Kizilkaya alti), T2 (kornis alti), T3 (yumusak alti), SERT (z >= SERT ise lav / derinlik kayasi).

Kullanim: python a8b_model.py denetim      -> asama8\denetim.txt
"""
import math
import os
import sys
import time

import numpy as np
from numba import njit, prange

from ortak import KOK

A6, A8 = os.path.join(KOK, "asama6"), os.path.join(KOK, "asama8")
C0 = 0.9487
#            Kizilkaya  Gordeles  yumusak  alt    sert (lav)
Ks = np.array([2e-7, 1e-6, 2e-6, 8e-7, 2e-7]) * C0
Ds = np.array([0.001, 0.01, 0.01, 0.005, 0.001])
Es = np.array([7.7e-6, 7.7e-6, 280e-6, 50e-6, 7.7e-6])
TANE, SMIN, TANC = math.tan(math.radians(28.6)), math.tan(math.radians(5.1)), math.tan(math.radians(35.0))
DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1])


@njit(parallel=True, cache=True)
def kayac(z, T1, T2, T3, SERT, kod):
    for i in prange(z.size):
        v = z[i]
        kod[i] = 4 if v >= SERT[i] else (0 if v >= T1[i] else (1 if v >= T2[i] else (2 if v >= T3[i] else 3)))


@njit(parallel=True, cache=True)
def alicilar(z, st, R, C, dx, rec, L):
    dg = dx * math.sqrt(2.0)
    for r in prange(R):
        for c in range(C):
            i = r * C + c
            rec[i] = i
            L[i] = np.inf
            if st[i] != 1:
                continue
            en = 0.0
            for k in range(8):
                rr, cc = r + DR[k], c + DC[k]
                if rr < 0 or cc < 0 or rr >= R or cc >= C:
                    continue
                j = rr * C + cc
                if st[j] == 0:
                    continue
                d = dg if DR[k] != 0 and DC[k] != 0 else dx
                s = (z[i] - z[j]) / d
                if s > en:
                    en = s
                    rec[i] = j
                    L[i] = d


@njit(cache=True)
def yigin(rec, nd, bas, don, sira):
    """Braun - Willett sirasi (alici once)."""
    n = rec.size
    nd[:] = 0
    for i in range(n):
        if rec[i] != i:
            nd[rec[i]] += 1
    bas[0] = 0
    for i in range(n):
        bas[i + 1] = bas[i] + nd[i]
        nd[i] = 0
    for i in range(n):
        j = rec[i]
        if j != i:
            don[bas[j] + nd[j]] = i
            nd[j] += 1
    m = 0
    yg = np.empty(n, np.int32)
    for k in range(n):
        if rec[k] != k:
            continue
        p = 1
        yg[0] = k
        while p:
            p -= 1
            i = yg[p]
            sira[m] = i
            m += 1
            for q in range(bas[i], bas[i + 1]):
                yg[p] = don[q]
                p += 1
    return m


@njit(cache=True)
def akarsu(z, rec, L, sira, A, A0, kod, K, dt):
    n = sira.size
    A[:] = A0
    for k in range(n - 1, -1, -1):
        i = sira[k]
        if rec[i] != i:
            A[rec[i]] += A[i]
    for k in range(n):
        i = sira[k]
        j = rec[i]
        if j != i and z[i] > z[j]:
            f = K[kod[i]] * dt * math.sqrt(A[i]) / L[i]
            z[i] = (z[i] + f * z[j]) / (1.0 + f)


@njit(parallel=True, cache=True)
def yayinim(z, dz, st, R, C, dx, kod, D, dt):
    q = dt / (dx * dx)
    for r in prange(R):
        for c in range(C):
            i = r * C + c
            dz[i] = 0.0
            if st[i] != 1:
                continue
            t = 0.0
            for k in (1, 3, 4, 6):
                rr, cc = r + DR[k], c + DC[k]
                if rr < 0 or cc < 0 or rr >= R or cc >= C:
                    continue
                j = rr * C + cc
                if st[j] != 0:
                    t += 0.5 * (D[kod[i]] + D[kod[j]]) * (z[j] - z[i])
            dz[i] = t * q
    for i in prange(z.size):
        z[i] += dz[i]


@njit(parallel=True, cache=True)
def hava(z, zy, st, rec, L, A, T1, T2, T3, SERT, E, dt, ac, tane, smin):
    """(a): yeni kotta kayac yeniden okunur (Landlab surumundeki gibi)."""
    for i in prange(z.size):
        zy[i] = z[i]
        if st[i] != 1:
            continue
        v = z[i]
        k = 4 if v >= SERT[i] else (0 if v >= T1[i] else (1 if v >= T2[i] else (2 if v >= T3[i] else 3)))
        j = rec[i]
        if j == i:
            continue
        s = tane if (k == 2 or k == 3) and A[i] < ac else smin
        d = v - z[j] - s * L[i]
        if d > 0:
            zy[i] = v - min(E[k] * dt, d)
    for i in prange(z.size):
        z[i] = zy[i]


@njit(parallel=True, cache=True)
def devril(z, zy, st, R, C, dx, T2, T3, SERT, tanc):
    """(b): kornis hucresi, kornis altinin komsuya egimi tan 35'i asarsa kornis altina iner."""
    n = 0
    dg = dx * math.sqrt(2.0)
    for r in prange(R):
        for c in range(C):
            i = r * C + c
            zy[i] = z[i]
            if st[i] != 1 or z[i] < T2[i] or z[i] >= SERT[i] or T3[i] >= T2[i]:
                continue
            for k in range(8):
                rr, cc = r + DR[k], c + DC[k]
                if rr < 0 or cc < 0 or rr >= R or cc >= C:
                    continue
                j = rr * C + cc
                if st[j] == 0:
                    continue
                d = dg if DR[k] != 0 and DC[k] != 0 else dx
                if (T2[i] - z[j]) / d > tanc:
                    zy[i] = T2[i] - 0.01
                    n += 1
                    break
    for i in prange(z.size):
        z[i] = zy[i]
    return n


@njit(cache=True)
def doldur(z, st, R, C, eps):
    """Oncelikli doldurma (ikili yigin). Cikislar (st 2) tohum. Doldurulan hucre sayisi doner."""
    n = z.size
    gor = np.zeros(n, np.uint8)
    hk = np.empty(n + 1)
    hi = np.empty(n + 1, np.int32)
    m = 0
    say = 0
    for i in range(n):
        if st[i] == 0:
            gor[i] = 1
        elif st[i] == 2:
            gor[i] = 1
            p = m
            m += 1
            while p > 0 and hk[(p - 1) >> 1] > z[i]:
                hk[p] = hk[(p - 1) >> 1]
                hi[p] = hi[(p - 1) >> 1]
                p = (p - 1) >> 1
            hk[p] = z[i]
            hi[p] = i
    while m:
        v, i = hk[0], hi[0]
        m -= 1
        if m:
            x, xi = hk[m], hi[m]
            p = 0
            while True:
                q = 2 * p + 1
                if q >= m:
                    break
                if q + 1 < m and hk[q + 1] < hk[q]:
                    q += 1
                if hk[q] >= x:
                    break
                hk[p] = hk[q]
                hi[p] = hi[q]
                p = q
            hk[p] = x
            hi[p] = xi
        r, c = i // C, i % C
        for k in range(8):
            rr, cc = r + DR[k], c + DC[k]
            if rr < 0 or cc < 0 or rr >= R or cc >= C:
                continue
            j = rr * C + cc
            if gor[j]:
                continue
            gor[j] = 1
            if z[j] <= v + eps:
                z[j] = v + eps
                say += 1
            x = z[j]
            p = m
            m += 1
            while p > 0 and hk[(p - 1) >> 1] > x:
                hk[p] = hk[(p - 1) >> 1]
                hi[p] = hi[(p - 1) >> 1]
                p = (p - 1) >> 1
            hk[p] = x
            hi[p] = j
    return say


@njit(cache=True)
def _kok(uf, i):
    while uf[i] != i:
        uf[i] = uf[uf[i]]
        i = uf[i]
    return i


@njit(cache=True)
def cukur_yolu(z, st, R, C, dx, rec, L, sira, lab, ei, ej):
    """Cukurlari kotu degistirmeden bosaltir (Cordonnier vd. 2019 duzeni): havza cizgesinde en alcak gecitler agaci,
    cukurdan gecide giden yol boyunca alicilar ters cevrilir. Cukur sayisi doner."""
    n = z.size
    nb = 1                                        # 0: cikislarin hepsi
    for k in range(n):
        i = sira[k]
        j = rec[i]
        if j == i:
            if st[i] == 1:
                lab[i] = nb
                nb += 1
            else:
                lab[i] = 0 if st[i] == 2 else -1
        else:
            lab[i] = lab[j]
    if nb == 1:
        return 0
    m = 0
    for r in range(R):
        for c in range(C):
            i = r * C + c
            if st[i] == 0:
                continue
            for k in (4, 5, 6, 7):
                rr, cc = r + DR[k], c + DC[k]
                if rr >= R or cc < 0 or cc >= C:
                    continue
                j = rr * C + cc
                if st[j] != 0 and lab[j] != lab[i]:
                    ei[m] = i
                    ej[m] = j
                    m += 1
    uf = np.arange(nb)
    best = np.empty(nb, np.int64)
    te = np.empty(nb, np.int64)
    nt = 0
    while True:
        best[:] = -1
        q = 0
        for e in range(m):                        # bilesenler arasi kenarlar; icte kalanlar atilir
            a, b = _kok(uf, lab[ei[e]]), _kok(uf, lab[ej[e]])
            if a == b:
                continue
            ei[q] = ei[e]
            ej[q] = ej[e]
            h = max(z[ei[q]], z[ej[q]])
            for x in (a, b):
                y = best[x]
                if y < 0 or h < max(z[ei[y]], z[ej[y]]):
                    best[x] = q
            q += 1
        m = q
        if m == 0:
            break
        kk = _kok(uf, 0)
        yeni = []
        for x in range(nb):
            e = best[x]
            if e < 0 or x == kk:
                continue
            a, b = _kok(uf, lab[ei[e]]), _kok(uf, lab[ej[e]])
            if a != b:
                uf[a] = b
                yeni.append((ei[e], ej[e]))
        if len(yeni) == 0:
            break
        for (i, j) in yeni:                       # agac kenarlari dizinin sonunda degil ayri tutulur
            te[nt] = np.int64(i) * n + j
            nt += 1
    # agaci 0'dan yonlendir
    der = np.zeros(nb + 1, np.int64)
    for e in range(nt):
        i, j = te[e] // n, te[e] % n
        der[lab[i] + 1] += 1
        der[lab[j] + 1] += 1
    for x in range(nb):
        der[x + 1] += der[x]
    ko = np.empty(2 * nt, np.int64)
    dol = der[:-1].copy()
    for e in range(nt):
        i, j = te[e] // n, te[e] % n
        ko[dol[lab[i]]] = e
        dol[lab[i]] += 1
        ko[dol[lab[j]]] = e
        dol[lab[j]] += 1
    gor = np.zeros(nb, np.uint8)
    yg = np.empty(nb, np.int64)
    yg[0] = 0
    gor[0] = 1
    p = 1
    while p:
        p -= 1
        u = yg[p]
        for w in range(der[u], der[u + 1]):
            e = ko[w]
            i, j = te[e] // n, te[e] % n
            if lab[i] == u:
                i, j = j, i                       # i: cocuk havzada, j: ust havzada
            v = lab[i]
            if gor[v]:
                continue
            gor[v] = 1
            yg[p] = v
            p += 1
            on, cur = j, i
            while True:
                nx = rec[cur]
                rec[cur] = on
                L[cur] = dx if abs(cur - on) == 1 or abs(cur - on) == C else dx * math.sqrt(2.0)
                if nx == cur:
                    break
                on = cur
                cur = nx
    return nb - 1


class Model:
    def __init__(self, Z, durum, dx, T1, T2, T3, SERT=None, taban=None, A0=None, ac=4000.0, dt=1000.0, doldur_her=0, cukurlu=False):
        self.R, self.C = Z.shape
        self.dx, self.dt, self.ac, self.doldur_her = dx, dt, ac, doldur_her
        f = lambda a: np.broadcast_to(np.asarray(a, float), Z.shape).astype(float).ravel().copy()
        self.z = Z.astype(float).ravel().copy()
        self.st = durum.astype(np.int8).ravel().copy()
        self.T1, self.T2, self.T3 = f(T1), f(T2), f(T3)
        self.SERT = f(np.inf if SERT is None else SERT)
        self.taban = f(50e-6 if taban is None else taban)
        self.A0 = np.where(self.st > 0, dx * dx, 0.0) if A0 is None else f(A0)
        n = self.z.size
        self.rec, self.sira = np.arange(n, dtype=np.int32), np.empty(n, np.int32)
        self.L, self.A, self.zy = np.empty(n), np.empty(n), np.empty(n)
        self.nd, self.don, self.bas = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n + 1, np.int32)
        self.kod = np.empty(n, np.int8)
        self.t, self.k, self.devrilen = 0.0, 0, 0
        self.cik = np.nonzero(self.st == 2)[0]
        self.cukurlu, self.ncukur = cukurlu, 0
        if cukurlu:
            self.lab, self.ei, self.ej = np.empty(n, np.int32), np.empty(2 * n, np.int32), np.empty(2 * n, np.int32)
        doldur(self.z, self.st, self.R, self.C, 1e-4)

    def akis(self):
        alicilar(self.z, self.st, self.R, self.C, self.dx, self.rec, self.L)
        yigin(self.rec, self.nd, self.bas, self.don, self.sira)
        if self.cukurlu:
            self.ncukur = cukur_yolu(self.z, self.st, self.R, self.C, self.dx, self.rec, self.L, self.sira, self.lab, self.ei, self.ej)
            if self.ncukur:
                yigin(self.rec, self.nd, self.bas, self.don, self.sira)

    def adim(self):
        dt = self.dt
        kayac(self.z, self.T1, self.T2, self.T3, self.SERT, self.kod)
        self.z[self.cik] -= self.taban[self.cik] * dt
        if self.doldur_her and self.k and self.k % self.doldur_her == 0:
            doldur(self.z, self.st, self.R, self.C, 1e-4)
        self.akis()
        akarsu(self.z, self.rec, self.L, self.sira, self.A, self.A0, self.kod, Ks, dt)
        yayinim(self.z, self.zy, self.st, self.R, self.C, self.dx, self.kod, Ds, dt)
        hava(self.z, self.zy, self.st, self.rec, self.L, self.A, self.T1, self.T2, self.T3, self.SERT, Es, dt, self.ac, TANE, SMIN)
        self.devrilen += devril(self.z, self.zy, self.st, self.R, self.C, self.dx, self.T2, self.T3, self.SERT, TANC)
        self.t += dt
        self.k += 1

    def kare(self):
        return self.z.reshape(self.R, self.C).copy()


def denetim():
    """Damsa havzasi: 20 m (Landlab senaryo D ile ayni girdi) ve 40 m A_c adaylari."""
    d = np.load(os.path.join(A6, "model_D", "kareler.npz"))
    m, Zh, zl, dx = d["maske"].astype(bool), d["Z_ham"].astype(float), d["z"], float(d["dx"])
    cik = tuple(d["cikis"])
    oz = ["A8b DENETIM (protokol 0): Damsa havzasi, numba - Landlab senaryo D"]

    def kos(Z, mk, ck, dx_, ac, cu=False):
        st = mk.astype(np.int8)
        st[ck] = 2
        md = Model(Z, st, dx_, 1555., 1532., 1300., ac=ac, cukurlu=cu, doldur_her=25 if cu else 0)
        k0 = md.kare()
        s, t0 = [], time.time()
        s.append((0., (k0[mk] >= 1532).mean(), (k0[mk] >= 1555).mean(), 0., k0))
        while md.t < 3e6 - 1:
            md.adim()
            if md.k % 1000 == 0:
                k = md.kare()
                s.append((md.t / 1e6, (k[mk] >= 1532).mean(), (k[mk] >= 1555).mean(), (k0[mk] - k[mk]).mean(), k))
        return s, time.time() - t0
    ref = [(i / 10, (zl[i][m] >= 1532).mean(), (zl[i][m] >= 1555).mean(), (zl[0][m] - zl[i][m]).mean(), zl[i]) for i in (0, 10, 20, 30)]
    s, sn = kos(Zh, m, cik, dx, 4000.)
    gec = True
    for a, b in zip(ref, s):
        f = b[4][m] - a[4][m]
        oz.append(f"  20 m t {a[0]:.0f}: kornis payi Landlab {a[1]:.4f} numba {b[1]:.4f} | Kizilkaya {a[2]:.4f} {b[2]:.4f} | alcalma {a[3]:.2f} {b[3]:.2f} m"
                  f" | dugum farki ortanca {np.median(np.abs(f)):.2f}, p95 {np.percentile(np.abs(f), 95):.2f} m")
        if a[0] > 0:
            gec &= abs(a[1] - b[1]) <= .02 and abs(a[3] - b[3]) <= .1 * a[3]
    oz.append(f"  sure {sn:.0f} s; HUKUM: {'GECTI' if gec else 'GECMEDI'}")
    s, sn = kos(Zh, m, cik, dx, 4000., True)
    g2 = True
    for a, b in zip(ref[1:], s[1:]):
        oz.append(f"  20 m, her adimda cukur cozumlu, t {a[0]:.0f}: kornis payi {a[1]:.4f} {b[1]:.4f} | alcalma {a[3]:.2f} {b[3]:.2f} m")
        g2 &= abs(a[1] - b[1]) <= .02 and abs(a[3] - b[3]) <= .1 * a[3]
    oz.append(f"  cukur cozumlu HUKUM: {'GECTI' if g2 else 'GECMEDI'} ({sn:.0f} s)")
    # 40 m
    R, C = m.shape[0] // 2 * 2, m.shape[1] // 2 * 2
    blk = lambda a: a[:R, :C].reshape(R // 2, 2, C // 2, 2)
    m4 = blk(m).mean((1, 3)) >= .5
    with np.errstate(all="ignore"):
        Z4 = np.nanmean(np.where(blk(m), blk(Zh), np.nan), (1, 3))
    Z4 = np.where(m4, Z4, 0)
    ck = (cik[0] // 2, cik[1] // 2)
    m4[ck] = True
    Z4[ck] = Zh[cik]
    en = None
    for ac in (4000., 8000., 16000., 32000.):
        s4, sn = kos(Z4, m4, ck, 40., ac)
        h = np.mean([abs(b[1] - a[1]) / a[1] for a, b in zip(ref[1:], s4[1:])] + [abs(b[3] - a[3]) / a[3] for a, b in zip(ref[1:], s4[1:])])
        oz.append(f"  40 m A_c {ac:6.0f}: kornis " + " ".join(f"{b[1]:.3f}" for b in s4) + " | alcalma " + " ".join(f"{b[3]:.1f}" for b in s4) + f" | bagil fark {h:.3f} ({sn:.0f} s)")
        if en is None or h < en[0]:
            en = (h, ac)
    oz.append(f"  20 m D (hedef)   : kornis " + " ".join(f"{a[1]:.3f}" for a in ref) + " | alcalma " + " ".join(f"{a[3]:.1f}" for a in ref))
    oz.append(f"SECILEN 40 m A_c {en[1]:.0f} m2")
    os.makedirs(A8, exist_ok=True)
    open(os.path.join(A8, "denetim.txt"), "w", encoding="utf-8").write("\n".join(oz) + "\n")
    print("\n".join(oz))


if __name__ == "__main__":
    if sys.argv[1:] == ["denetim"]:
        denetim()
