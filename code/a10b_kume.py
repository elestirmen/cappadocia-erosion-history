r"""Asama 10b: model kumesi (protokol asama10\OKUBENI.txt 2). Uyeler uyeler.csv; yuzey takimi asama9\g15.
Kullanim: python a10b_kume.py denetim           -> K4 degerleriyle 300 bin yil, kosu_GPK4 kareleriyle fark; coken ovanin bugune inmesi
          python a10b_kume.py uye U01 [500] [R2] -> tek uye; [500] adim (yil), [R1|R2] vadi yeri bilinmeyen baslangic (saglamlik)
          python a10b_kume.py kuyruk [6]         -> biten uyeleri atlayarak hepsi, 6'si yan yana
Cikti asama10\kume\U01\: kosu.csv, z_10.npy (1 milyon yil once), z_00.npy (bugun), bitti.json"""
import csv
import json
import math
import os
import subprocess
import sys
import time

os.environ["YE_G15"] = "1"
import numpy as np
from scipy import ndimage as ndi

import a8b_model as m8
from a9b_kosu import BAS, TABAN, esikli
from ortak import KOK

G15, A10 = os.path.join(KOK, "asama9", "g15"), os.path.join(KOK, "asama10")
KUME = os.path.join(A10, "kume")
K4 = dict(uye="K4", tarih="G", ova="sabit", K_tuf=5e-6, oran_kapak=1., esik_kapak=50., E_tuf=280., yamac_esik=28.6, yayinim_kat=1.)


def uyeler():
    s = list(csv.DictReader(open(os.path.join(A10, "uyeler.csv"), encoding="utf-8")))
    return {u["uye"]: {k: (v if k in ("uye", "tarih", "ova") else float(v)) for k, v in u.items()} for u in s}


def ova_farki(g, Z):
    """kapali ovanin baslangictaki fazla yuksekligi: kenarindaki eski duzluk - bugunku taban (>= 0)"""
    gr = g["graben"]
    S0 = g["S0"].astype(float)
    ix = ndi.distance_transform_edt(gr, return_distances=False, return_indices=True)
    d = S0[tuple(ix)]
    return np.where(gr, np.maximum(ndi.gaussian_filter(d, 15, mode="nearest") - Z, 0), 0.0)


def r_yuzey(d, g, tohum):
    """a9a ZR'si, istenen tohumla: 1 m'lik ilintili puruz, yalniz Kizilirmak yatagi verili"""
    if tohum == 1:
        return g["ZR"].astype(float)
    S0, SR = g["S0"].astype(float), g["SERT"].astype(float)
    sab = np.isfinite(np.where(SR == -np.inf, 0, SR)) | g["graben"] | (d["durum"] != 1)
    q = ndi.gaussian_filter(np.random.default_rng(tohum).normal(size=S0.shape), 2.5)
    ol = np.where(ndi.maximum_filter(g["A"] > 8e9, 5), 30.0, 0.0)
    return np.where(g["graben"], g["ZR"], S0 + np.where(sab, 0, q / q.std()) - np.where(sab, 0, ol)).astype(float)


class Kosu:
    def __init__(self, p, dt=1000, bas="P"):
        d, g = np.load(os.path.join(G15, "girdi20.npz")), np.load(os.path.join(G15, "girdi9.npz"))
        self.p, self.dt, T = p, dt, p["tarih"]
        k, o = p["K_tuf"], p["oran_kapak"]
        m8.Ks = np.array([k * o, k * o, k, .4 * k, 2e-7]) * m8.C0
        m8.Es = np.array([7.7e-6, 7.7e-6, p["E_tuf"] * 1e-6, 50e-6, 7.7e-6])
        m8.Ds = np.array([0.001, 0.01, 0.01, 0.005, 0.001]) * p["yayinim_kat"]
        m8.TANE = math.tan(math.radians(p["yamac_esik"]))
        m8.akarsu = esikli(p["esik_kapak"] * 1e-6)
        Z0 = g["ZP"] if bas == "P" else r_yuzey(d, g, int(bas[1:]))
        self.md = md = m8.Model(Z0, d["durum"], 20.0, g["T1"], g["T2"], g["T3"], g["SERT"], taban=0.0, A0=d["A0"], ac=4000.0, dt=float(dt), doldur_her=round(25000 / dt), cukurlu=True)
        self.Zb = np.load(os.path.join(G15, "kare", "z_00.npy")).astype(float)
        zb, tb = self.Zb.ravel(), d["taban"].ravel()
        self.n = n = np.nonzero((md.st == 2) & (tb > 0))[0]
        self.bz = md.z[n].copy()
        self.zb, self.T = zb[n], T
        self.K = round(BAS[T] * 10)
        self.gr, self.T2 = g["graben"], g["T2"].astype(float)
        self.S0, self.tl, self.gv = g["S0"].astype(float), d["talep"], d["guven"] & d["talep"]
        md.z[n] = self.hedef(BAS[T])
        self.hiz = None
        if p["ova"] == "coken":
            # yukseltilmis ova yuzeyinin kapali cukurlari once doldurulur; cokme miktari bu cukursuz yuzeyden bugunku tabana
            ilk = md.z.copy()
            md.z += ova_farki(g, self.Zb).ravel()
            m8.doldur(md.z, md.st, md.R, md.C, 1e-4)
            gr = self.gr.ravel()
            f = np.where(gr, np.maximum(md.z - ilk, 0), 0.0)
            self.dis_dolgu = (md.z - ilk)[~gr]                     # ova disinda kalan dolgu (denetim)
            self.oi = np.nonzero(f > 0)[0]
            self.hiz = f[self.oi] / (self.K * 1e5)                 # m / yil
            for a in (md.T1, md.T2, md.T3, md.SERT):
                a[self.oi] += f[self.oi]

    def hedef(self, t):
        if self.T == "O" and t > 2.7:
            return self.bz + (self.zb + 214 - self.bz) * np.clip((3.5 - t) / .8, 0, 1)
        return np.minimum(self.zb + np.interp(t, *TABAN[self.T]), self.bz)

    def cok(self):
        if self.hiz is not None:
            for a in (self.md.z, self.md.T1, self.md.T2, self.md.T3, self.md.SERT):
                a[self.oi] -= self.hiz * self.dt

    def yuzbin(self, k):
        """bugunden k + 1 yuz bin yil onceden k yuz bin yil onceye"""
        N = round(1e5 / self.dt)
        for j in range(N):
            self.md.taban[self.n] = (self.md.z[self.n] - self.hedef((k + 1) / 10 - (j + 1) / N / 10)) / self.dt
            self.cok()
            self.md.adim()


def tek(ad, dt=1000, bas="P"):
    p = uyeler()[ad]
    cik = os.path.join(KUME, ad + (f"_{dt}" if dt != 1000 else "") + (bas if bas != "P" else ""))
    os.makedirs(cik, exist_ok=True)
    q, t0, sat = Kosu(p, dt, bas), time.time(), []
    md = q.md

    def yaz(k):
        z = md.kare()
        a = q.S0 - z
        sat.append(dict(once=k / 10, alcalma_guven=round(float(a[q.gv].mean()), 2), kornis_pay=round(float((z >= q.T2)[q.gv].mean()), 4), nehir=round(float(md.z[q.n].min()), 1),
                        ova_fark=round(float(np.median((z - q.Zb)[q.gr])), 1), cukur=int(md.ncukur), sure_s=round(time.time() - t0)))
        print(ad, sat[-1], flush=True)
        with open(os.path.join(cik, "kosu.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sat[0]))
            w.writeheader()
            w.writerows(sat)
        if k in (0, 10):
            np.save(os.path.join(cik, f"z_{k:02d}.npy"), z.astype(np.float32))
        return z
    yaz(q.K)
    for k in range(q.K - 1, -1, -1):
        q.yuzbin(k)
        z = yaz(k)
        if not np.isfinite(z).all():
            break
    s = sat[-1]
    neden = [n for n, k in (("sonsuz deger", not np.isfinite(z).all()), ("nehir cikisi", abs(s["nehir"] - 901.2) > 1.3),
                            ("ova tabani", p["ova"] == "coken" and np.median(np.abs(z - q.Zb)[q.gr]) > 20)) if k]
    json.dump(dict(uye=ad, dt=dt, bas=bas, gecerli=not neden, neden=neden, sure_s=s["sure_s"]), open(os.path.join(cik, "bitti.json"), "w"))


def denetim():
    q = Kosu(K4)
    for k in (26, 25, 24):
        q.yuzbin(k)
        e = np.load(os.path.join(G15, "kosu_GPK4", f"z_{k}.npy"))
        f = np.abs(q.md.kare() - e)
        print(f"K4 {k / 10} milyon yil once: kosu_GPK4 ile en buyuk fark {f.max():.5f} m", flush=True)
    denetim_ova()


def denetim_ova():
    ilk = Kosu(K4).md.z.copy()                                     # sabit ovanin baslangici (= bugunku taban)
    q = Kosu(dict(K4, ova="coken"))
    gr = q.gr.ravel()
    print("coken baslangic, ovada bugunden yukseklik %10/50/90:", np.percentile((q.md.z - ilk)[gr], (10, 50, 90)).round(0))
    print("ova disinda dolgu: maks %.1f m, > 1 m olan %.2f km2" % (q.dis_dolgu.max(), (q.dis_dolgu > 1).sum() * 4e-4))
    N = q.K * 100
    for k in range(N):
        q.cok()
        if (k + 1) % (N // 4) == 0 and k + 1 < N:                  # cokerken kapali cukur olusuyor mu (islemsiz)
            z = q.md.z.copy()
            m8.doldur(z, q.md.st, q.md.R, q.md.C, 1e-4)
            d = (z - q.md.z)[gr]
            print("  cokmenin %%%d'inde ovada cukur dolgusu: ortanca %.2f, %%95 %.1f, maks %.1f m" % (25 * round((k + 1) * 4 / N), np.median(d), np.percentile(d, 95), d.max()))
    print("coken, islemler kapali: bugunku tabandan en buyuk fark %.5f m" % np.abs(q.md.z - ilk)[gr].max())
    st = (q.md.st == 2) & ~np.isin(np.arange(ilk.size), q.n)
    print("kapali ova cikislari:", st.sum(), "ova icinde:", int(gr[st].sum()), "disarida (E, N):", [(645997 + (i % q.md.C + .5) * 20, 4297190 - (i // q.md.C + .5) * 20) for i in np.nonzero(st & ~gr)[0]])


def kuyruk(es=6):
    U = uyeler()
    sira = sorted((a for a in U if not os.path.exists(os.path.join(KUME, a, "bitti.json"))), key=lambda a: (-BAS[U[a]["tarih"]], a))
    os.makedirs(KUME, exist_ok=True)
    ort, calisan = dict(os.environ, NUMBA_NUM_THREADS="4"), {}
    print("kalan uye", len(sira), flush=True)
    while sira or calisan:
        while sira and len(calisan) < es:
            a = sira.pop(0)
            calisan[a] = subprocess.Popen([sys.executable, __file__, "uye", a], env=ort, stdout=open(os.path.join(KUME, a + ".log"), "w"), stderr=subprocess.STDOUT,
                                          creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        time.sleep(5)
        for a, s in list(calisan.items()):
            if s.poll() is not None:
                del calisan[a]
                ok = os.path.exists(os.path.join(KUME, a, "bitti.json"))
                print(time.strftime("%H:%M"), a, "bitti" if ok else f"HATA (kod {s.returncode})", "| kalan", len(sira) + len(calisan), flush=True)


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "denetim":
        denetim()
    elif k == "denetim_ova":
        denetim_ova()
    elif k == "kuyruk":
        kuyruk(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif k == "uye":
        ek = sys.argv[3:]
        tek(sys.argv[2], next((int(e) for e in ek if e.isdigit()), 1000), next((e for e in ek if e[0] == "R"), "P"))
