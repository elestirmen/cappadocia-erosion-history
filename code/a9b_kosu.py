r"""Asama 9b: gecmisten bugune kosular (protokol asama9\OKUBENI.txt 0). Model ve parametreler a8d ile ayni; degisen baslangic yuzeyi ve nehir tabani.
Kullanim: python a9b_kosu.py            -> alti kosu (G, O, E x R, V) paralel
          python a9b_kosu.py G V        [K1 ... K7] -> tek kosu (kesif surumu); cikti asama9\kosu_GV\ z_XX.npy, a_XX.npy (XX: bugunden kac yuz bin yil once), kosu.csv"""
import csv
import os
import subprocess
import sys
import time

import numpy as np

from ortak import KOK

A8, A9 = os.path.join(KOK, "asama8"), os.path.join(KOK, "asama9")
G15 = os.path.join(KOK, "asama9", "g15")                          # GEM-15 + IHA yuzeyli takim: ortam degiskeni YE_G15=1
if os.environ.get("YE_G15"):
    A8 = A9 = G15
BAS = {"G": 2.7, "O": 3.5, "E": 5.2}
# bugunden once (milyon yil), bugunku yataktan yukseklik (m)
TABAN = {"G": ([0, 2.7], [0, 214]), "O": ([0, 2.7, 3.5], [0, 214, 1e3]), "E": ([0, 2.5, 5.0, 5.2], [0, 100, 400, 400])}

# kesif (protokoldeki kosulara girmez): kapagin derede kazilabilirligi; Kizilkaya, Gordeles, yumusak, alt, lav
KESIF = {"K1": (6e-7, 1e-6, 2e-6, 8e-7, 2e-7), "K2": (2e-6, 2e-6, 2e-6, 8e-7, 2e-7), "K3": (5e-6, 5e-6, 5e-6, 2e-6, 2e-7)}
KESIF.update(K4=KESIF["K3"], K5=KESIF["K3"], K6=(8e-6, 8e-6, 8e-6, 3.2e-6, 2e-7), K7=(8e-6, 8e-6, 8e-6, 3.2e-6, 2e-7))
ESIK = dict(K4=50e-6, K5=150e-6, K6=150e-6, K7=300e-6)             # kapakta (Kizilkaya, Gordeles) esik, m / yil


def esikli(e):
    """a8b akarsu + kapakta esik: E = maks(0, K kok(A) S - e); ortuk."""
    import math

    from numba import njit

    @njit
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
                y = (z[i] + f * z[j] + (e * dt if kod[i] <= 1 else 0.0)) / (1.0 + f)
                if y < z[i]:
                    z[i] = y
    return akarsu


VAR = sys.argv[3] if len(sys.argv) > 3 else ""


def tek(T, I):
    import a8b_model as m8
    d, g = np.load(os.path.join(A8, "girdi20.npz")), np.load(os.path.join(A9, "girdi9.npz"))
    if VAR:
        m8.Ks = np.array(KESIF[VAR]) * m8.C0
        if VAR in ESIK:
            m8.akarsu = esikli(ESIK[VAR])
    cik = os.path.join(A9, f"kosu_{T}{I}{VAR}")
    os.makedirs(cik, exist_ok=True)
    tl, gv = d["talep"], d["guven"] & d["talep"]
    md = m8.Model(g["Z" + I], d["durum"], 20.0, g["T1"], g["T2"], g["T3"], g["SERT"], taban=0.0, A0=d["A0"], ac=4000.0, doldur_her=25, cukurlu=True)
    zb = np.load(os.path.join(A8, "kare", "z_00.npy")).astype(float).ravel()
    tb = d["taban"].ravel()
    n = np.nonzero((md.st == 2) & (tb > 0))[0]                     # Kizilirmak cikislari
    bz = md.z[n].copy()
    x, y = TABAN[T]

    def hedef(t):
        o = np.interp(t, x, y)
        if T == "O" and t > 2.7:                                   # gol doneminden T0'a: eski yuzeyden duz inis
            return bz + (zb[n] + 214 - bz) * np.clip((3.5 - t) / .8, 0, 1)
        return np.minimum(zb[n] + o, bz)
    T2 = g["T2"].astype(float)
    z0, sat, t0 = md.kare(), [], time.time()

    def yaz(k):
        z = md.kare()
        md.akis()
        m8.kayac(md.z, md.T1, md.T2, md.T3, md.SERT, md.kod)
        m8.akarsu(md.z.copy(), md.rec, md.L, md.sira, md.A, md.A0, md.kod, m8.Ks, 1.0)
        if I in "VP" or k % 5 == 0:
            np.save(os.path.join(cik, f"z_{k:02d}.npy"), z.astype(np.float32))
            np.save(os.path.join(cik, f"a_{k:02d}.npy"), np.clip(20 * np.log10(np.maximum(md.A, 1)), 0, 255).astype(np.uint8).reshape(z.shape))
        a = z0 - z
        sat.append(dict(once=k / 10, kornis_km2=round(float((tl & (z >= T2)).sum() * 4e-4), 2), alcalma_guven=round(float(a[gv].mean()), 2),
                        alcalma_harita=round(float(a[tl].mean()), 2), hacim_km3=round(float(a[tl].sum() * 400 / 1e9), 2),
                        nehir=round(float(md.z[n].min()), 1), cukur=md.ncukur, sure_s=round(time.time() - t0)))
        print(T + I, sat[-1], flush=True)
        with open(os.path.join(cik, "kosu.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sat[0]))
            w.writeheader()
            w.writerows(sat)
    K = round(BAS[T] * 10)
    md.z[n] = hedef(BAS[T])
    yaz(K)
    for k in range(K - 1, -1, -1):
        for j in range(100):
            md.taban[n] = (md.z[n] - hedef((k + 1) / 10 - (j + 1) / 1000)) / md.dt
            md.adim()
        yaz(k)
    assert np.isfinite(md.z).all()


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        tek(sys.argv[1], sys.argv[2])
    else:
        ort = dict(os.environ, NUMBA_NUM_THREADS="4")
        p = [subprocess.Popen([sys.executable, __file__, T, I], env=ort, stdout=open(os.path.join(A9, f"kosu_{T}{I}.log"), "w"), stderr=subprocess.STDOUT)
             for T in "GOE" for I in "VR"]
        print([q.wait() for q in p])
