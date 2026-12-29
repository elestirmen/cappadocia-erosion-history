r"""Asama 10e: gelecek kosulari (S5) ve saglamlik (protokol asama10\OKUBENI.txt 4; kume bitmeden, hicbir uye olcusu gorulmeden yazildi).
Kullanim: python a10e_gelecek.py denetim   -> K4 ile 300 bin yil, asama9\g15\kosu.csv satirlariyla fark
          python a10e_gelecek.py sec       -> sonuc\secim.json: en iyi 3 (saglamlik) ve S5 takimi (sonuc\olcu.csv'den, protokol kurali)
          python a10e_gelecek.py kuyruk    -> saglamlik (500 yil adim, R1, R2) + gelecek kosulari, 6'si yan yana; bitenler atlanir
          python a10e_gelecek.py uye U01   -> tek uyenin gelecegi, asama10\gelecek\U01\: kosu.csv, z_05 / 10 / 20 / 30.npy, bitti.json
          python a10e_gelecek.py ozet      -> sonuc\saglamlik.csv, gelecek.csv, hukum_s5.txt"""
import csv
import json
import math
import os
import subprocess
import sys
import time

os.environ["YE_G15"] = "1"
import numpy as np

import a8b_model as m8
from a10b_kume import K4, KUME, uyeler
from a9b_kosu import BAS, esikli
from ortak import KOK

G15, A10 = os.path.join(KOK, "asama9", "g15"), os.path.join(KOK, "asama10")
SON, GEL = os.path.join(A10, "sonuc"), os.path.join(A10, "gelecek")
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")


def gelecek(p, n, cik=None):
    """gercek bugunden n x 100 bin yil; kurulum a9h_g15.kos ile ayni (Kizilirmak 50 m / milyon yil, ova sabit), kurallar uyenin"""
    d, kz = np.load(os.path.join(G15, "girdi20.npz")), np.load(os.path.join(G15, "kuzey.npy"))
    k, o = p["K_tuf"], p["oran_kapak"]
    m8.Ks = np.array([k * o, k * o, k, .4 * k, 2e-7]) * m8.C0
    m8.Es = np.array([7.7e-6, 7.7e-6, p["E_tuf"] * 1e-6, 50e-6, 7.7e-6])
    m8.Ds = np.array([0.001, 0.01, 0.01, 0.005, 0.001]) * p["yayinim_kat"]
    m8.TANE = math.tan(math.radians(p["yamac_esik"]))
    m8.akarsu = esikli(p["esik_kapak"] * 1e-6)
    md = m8.Model(d["Z"], d["durum"], 20.0, d["T1"], d["T2"], d["T3"], d["SERT"], taban=d["taban"], A0=d["A0"], ac=4000.0, doldur_her=25, cukurlu=True)
    tl, T2 = d["talep"], d["T2"].astype(float)
    kap, gv = tl & np.isfinite(T2) & (d["SERT"] == np.inf), tl & d["guven"]
    z0, sat, t0 = md.kare(), [], time.time()
    for i in range(n + 1):
        if i:
            for _ in range(100):
                md.adim()
        z = md.kare()
        a = z0 - z
        sat.append(dict(t=i / 10, kapak_km2=round(float((kap & (z >= T2)).sum() * 4e-4), 2), alcalma=round(float(a[tl].mean()), 2),
                        kapak_kuzey=round(float((kap & gv & kz & (z >= T2)).sum() * 4e-4), 2), alcalma_kuzey=round(float(a[gv & kz].mean()), 2),
                        kapak_guney=round(float((kap & gv & ~kz & (z >= T2)).sum() * 4e-4), 2), alcalma_guney=round(float(a[gv & ~kz].mean()), 2), sure_s=round(time.time() - t0)))
        print(p["uye"], sat[-1], flush=True)
        if cik:
            with open(os.path.join(cik, "kosu.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(sat[0]))
                w.writeheader()
                w.writerows(sat)
            if i in (5, 10, 20, 30):
                np.save(os.path.join(cik, f"z_{i:02d}.npy"), z.astype(np.float32))
        if not np.isfinite(z).all():
            break
    return sat, bool(np.isfinite(z).all())


def denetim():
    e = {float(s["t"]): s for s in csv.DictReader(open(os.path.join(G15, "kosu.csv"), encoding="utf-8"))}
    s, _ = gelecek(K4, 3)
    f = [(abs(a["kapak_km2"] - float(e[a["t"]]["kornis_km2"])), abs(a["alcalma"] - float(e[a["t"]]["alcalma_ort"]))) for a in s]
    m = np.max(f, 0)
    print("K4, asama9 gelecek kosusuyla en buyuk fark: kapak %.2f km2, alcalma %.2f m -> %s" % (*m, "TUTTU" if (m <= .02).all() else "TUTMADI"))


def tek(ad):
    cik = os.path.join(GEL, ad)
    os.makedirs(cik, exist_ok=True)
    s, ok = gelecek(uyeler()[ad], 30, cik)
    json.dump(dict(uye=ad, gecerli=ok, sure_s=s[-1]["sure_s"]), open(os.path.join(cik, "bitti.json"), "w"))


def sec():
    import pandas as pd
    T = pd.read_csv(os.path.join(SON, "olcu.csv"))
    T = T[(T.dt == 1000) & (T.bas == "P") & T.gecerli]
    assert len(T) >= 65, "7'den cok gecersiz ya da eksik uye: dur (protokol 2.5)"
    gec = T[(T.kuzey_gecen >= 4) & (T.guney_gecen >= 4)].ad.tolist()
    s = dict(en_iyi3=T.nsmallest(3, "butun_sapma").ad.tolist(), iki_yari_gecen=gec, takim=gec if len(gec) >= 8 else T.nsmallest(8, "butun_sapma").ad.tolist(),
             takim_adi="iki yari kosulunu gecenler" if len(gec) >= 8 else "en az kotu sekiz")
    json.dump(s, open(os.path.join(SON, "secim.json"), "w"), indent=1)
    print(s)


def kuyruk(es=6):
    s, U = json.load(open(os.path.join(SON, "secim.json"))), uyeler()
    M, E = os.path.join(B, "a10b_kume.py"), os.path.abspath(__file__)
    isler = [(BAS[U[a]["tarih"]] * 2, a + "_500", [M, "uye", a, "500"], os.path.join(KUME, a + "_500")) for a in s["en_iyi3"]]
    isler += [(BAS[U[a]["tarih"]], a + r, [M, "uye", a, r], os.path.join(KUME, a + r)) for a in s["en_iyi3"] for r in ("R1", "R2")]
    isler += [(3.0, "gelecek_" + a, [E, "uye", a], os.path.join(GEL, a)) for a in s["takim"]]
    sira = sorted((i for i in isler if not os.path.exists(os.path.join(i[3], "bitti.json"))), key=lambda i: -i[0])
    os.makedirs(GEL, exist_ok=True)
    ort, calisan = dict(os.environ, NUMBA_NUM_THREADS="4"), {}
    print("kalan is", len(sira), [i[1] for i in sira], flush=True)
    while sira or calisan:
        while sira and len(calisan) < es:
            i = sira.pop(0)
            calisan[i[1]] = (subprocess.Popen([sys.executable] + i[2], env=ort, stdout=open(os.path.join(GEL, i[1] + ".log"), "w"), stderr=subprocess.STDOUT,
                                              creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS), i[3])
        time.sleep(5)
        for a, (p, c) in list(calisan.items()):
            if p.poll() is not None:
                del calisan[a]
                print(time.strftime("%H:%M"), a, "bitti" if os.path.exists(os.path.join(c, "bitti.json")) else f"HATA (kod {p.returncode})", "| kalan", len(sira) + len(calisan), flush=True)


def ozet():
    import pandas as pd

    import a10d_olcu as k10
    k10.olc()
    T, s = pd.read_csv(os.path.join(SON, "olcu.csv")).set_index("ad"), json.load(open(os.path.join(SON, "secim.json")))
    met, sat = [], []
    for a in s["en_iyi3"]:
        for ek in ("_500", "R1", "R2"):
            x, y = T.loc[a], T.loc[a + ek]
            sat.append(dict(uye=a, kosu=ek.strip("_"), gecerli=y.gecerli,
                            B1=x.butun_B1, B1_yeni=y.butun_B1, sapma=x.butun_sapma, sapma_yeni=y.butun_sapma, gecen=x.butun_gecen, gecen_yeni=y.butun_gecen))
    S = pd.DataFrame(sat)
    S.to_csv(os.path.join(SON, "saglamlik.csv"), index=False)
    d = S[S.kosu == "500"]
    duy = ((d.B1_yeni - d.B1).abs() > .05) | ((d.sapma_yeni - d.sapma).abs() > .2)
    r = S[S.kosu != "500"]
    dus = (r.gecen - r.gecen_yeni) >= 2
    met.append("SAGLAMLIK adim 500 yil: " + ("ADIMA DUYARLI " + str(list(d.uye[duy])) if duy.any() else "duyarli degil"))
    met.append("SAGLAMLIK vadi yeri verilmeyen baslangic: " + (f"VADILERIN YERININ ONCEDEN VERILMESINE BAGLI ({int(dus.sum())} / {len(r)} kosuda gecen olcut 2+ dustu)" if dus.any() else "2+ dusus yok"))
    met.append(S.to_string(index=False))
    F = pd.concat([pd.read_csv(os.path.join(GEL, a, "kosu.csv")).assign(uye=a) for a in s["takim"]])
    F.to_csv(os.path.join(SON, "gelecek.csv"), index=False)
    tut = []
    met.append(f"S5 takim: {s['takim_adi']} {s['takim']}")
    for t in (.5, 1., 2., 3.):
        x = F[F.t.round(1) == t]
        for k in ("kapak_km2", "alcalma"):
            v = x[k].to_numpy()
            g = (v.max() - v.min()) / np.median(v)
            if t == 1.:
                tut.append(g <= .5)
            met.append(f"  {t} milyon yil {k}: en az {v.min():.1f}, ortanca {np.median(v):.1f}, en cok {v.max():.1f} | (en cok - en az) / ortanca {g:.2f}")
    met.append("S5 HUKUM: " + ("KULLANILABILIR" if all(tut) else "KULLANILAMAZ"))
    open(os.path.join(SON, "hukum_s5.txt"), "w", encoding="utf-8").write("\n".join(met) + "\n")
    print("\n".join(met))


if __name__ == "__main__":
    k = sys.argv[1]
    tek(sys.argv[2]) if k == "uye" else dict(denetim=denetim, sec=sec, kuyruk=kuyruk, ozet=ozet)[k]()
