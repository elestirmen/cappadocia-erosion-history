r"""Asama 10f: esli kosular (protokol asama10\esli\PROTOKOL.txt). Kumenin kosucusunu (a10b.Kosu) oldugu gibi kullanir.
Kullanim: python a10f_esli.py sec      -> esli\isler.csv (50 kosu, protokol 1)
          python a10f_esli.py denetim  -> U20'nin ilk 200 bin yili kume\U20\kosu.csv ile ayni mi
          python a10f_esli.py kuyruk [6]  -> bitenler atlanir, 6'si yan yana
          python a10f_esli.py is U49G  -> tek kosu; cikti esli\U49G\: kosu.csv, z_00.npy, bitti.json"""
import csv
import json
import os
import subprocess
import sys
import time

os.environ["YE_G15"] = "1"
import numpy as np
import pandas as pd
import psutil

from a9b_kosu import BAS
from a10b_kume import A10, KUME, Kosu, uyeler

ES = os.path.join(A10, "esli")
SEKIZ, UC = ("U49", "U20", "U60", "U03", "U33", "U05", "U41", "U58"), ("U49", "U20", "U60")


def isler():
    return pd.read_csv(os.path.join(ES, "isler.csv")).set_index("ad")


def sec():
    T = pd.read_csv(os.path.join(A10, "sonuc", "olcu.csv"))
    T = T[(T.dt == 1000) & (T.bas == "P") & T.gecerli.astype(bool)]
    s = []
    for t in "GOE":
        for u in T[T.tarih == t].nsmallest(6, "butun_sapma").uye:
            s += [dict(ad=u + y, uye=u, deney="E1", tarih=y, ova=T.set_index("uye").ova[u], kapak=45) for y in "GOE" if y != t]
    U = uyeler()
    s += [dict(ad=u + "c", uye=u, deney="E2", tarih=U[u]["tarih"], ova={"sabit": "coken", "coken": "sabit"}[U[u]["ova"]], kapak=45) for u in SEKIZ]
    s += [dict(ad=f"{u}h{h}", uye=u, deney="E3", tarih=U[u]["tarih"], ova=U[u]["ova"], kapak=h) for u in UC for h in (20, 55)]
    D = pd.DataFrame(s)
    D.to_csv(os.path.join(ES, "isler.csv"), index=False)
    my = D.tarih.map(BAS).sum()
    print(D.groupby("deney").size().to_dict(), "takimlar", sorted(D[D.deney == "E1"].uye.unique()), f"| toplam {my:.0f} milyon yil, ~{my / 6 * 770 / 3600:.1f} saat")


def kur(i):
    p = dict(uyeler()[i.uye], tarih=i.tarih, ova=i.ova)
    q = Kosu(p)
    if i.kapak != 45:
        m = q.md
        k = np.isfinite(m.T1) & np.isfinite(m.T2) & (np.abs(m.T1 - m.T2 - 23) < .05)
        u = m.T2[k] + 45
        m.T1[k], m.T2[k] = u - i.kapak * 22 / 45, u - i.kapak
        m.T3[k] = np.minimum(m.T3[k], u - i.kapak - 1)
        print("kapak", i.kapak, "m; degisen hucre payi", round(float(k.mean()), 3), flush=True)
    return p, q


def satir(q, k, z, t0):
    a = q.S0 - z
    return dict(once=k / 10, alcalma_guven=round(float(a[q.gv].mean()), 2), kornis_pay=round(float((z >= q.T2)[q.gv].mean()), 4), nehir=round(float(q.md.z[q.n].min()), 1),
                ova_fark=round(float(np.median((z - q.Zb)[q.gr])), 1), cukur=int(q.md.ncukur), sure_s=round(time.time() - t0))


def tek(ad):
    i, cik, t0 = isler().loc[ad], os.path.join(ES, ad), time.time()
    os.makedirs(cik, exist_ok=True)
    p, q = kur(i)
    sat = [satir(q, q.K, q.md.kare(), t0)]
    for k in range(q.K - 1, -1, -1):
        q.yuzbin(k)
        z = q.md.kare()
        sat.append(satir(q, k, z, t0))
        print(ad, sat[-1], flush=True)
        with open(os.path.join(cik, "kosu.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sat[0]))
            w.writeheader()
            w.writerows(sat)
        if not np.isfinite(z).all():
            break
    np.save(os.path.join(cik, "z_00.npy"), z.astype(np.float32))
    s = sat[-1]
    neden = [n for n, k in (("sonsuz deger", not np.isfinite(z).all()), ("nehir cikisi", abs(s["nehir"] - 901.2) > 1.3),
                            ("ova tabani", p["ova"] == "coken" and np.median(np.abs(z - q.Zb)[q.gr]) > 20)) if k]
    json.dump(dict(ad=ad, gecerli=not neden, neden=neden, sure_s=s["sure_s"]), open(os.path.join(cik, "bitti.json"), "w"))


def denetim():
    e = pd.read_csv(os.path.join(KUME, "U20", "kosu.csv"))
    q, t0, f = Kosu(uyeler()["U20"]), time.time(), []
    for n, k in enumerate((q.K, q.K - 1, q.K - 2)):
        if n:
            q.yuzbin(k)
        s = satir(q, k, q.md.kare(), t0)
        f.append(max(abs(s[c] - e[c][n]) for c in ("once", "alcalma_guven", "kornis_pay", "nehir", "ova_fark")))
    print("DENETIM U20, ilk 200 bin yil: en buyuk fark", max(f), "->", "TUTTU" if max(f) == 0 else "TUTMADI", f"({time.time() - t0:.0f} s)")


def kuyruk(es=6):
    D = isler()
    sira = sorted((a for a in D.index if not os.path.exists(os.path.join(ES, a, "bitti.json"))), key=lambda a: (-BAS[D.tarih[a]], a))
    ort, calisan, son = dict(os.environ, NUMBA_NUM_THREADS="4"), {}, 0.
    print(time.strftime("%d.%m %H:%M"), "kalan is", len(sira), flush=True)
    while sira or calisan:
        # baska isler (Terra vb.) calisiyor olabilir: dakikada en cok bir yeni kosu, yalniz bos bellek > 6 GB ise
        if sira and len(calisan) < es and time.time() - son > 60 and psutil.virtual_memory().available > 6 * 2 ** 30:
            a, son = sira.pop(0), time.time()
            calisan[a] = subprocess.Popen([sys.executable, os.path.abspath(__file__), "is", a], env=ort, stdout=open(os.path.join(ES, a + ".log"), "w"), stderr=subprocess.STDOUT,
                                          creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        time.sleep(5)
        for a, s in list(calisan.items()):
            if s.poll() is not None:
                del calisan[a]
                y = os.path.join(ES, a, "bitti.json")
                print(time.strftime("%d.%m %H:%M"), a, ("bitti" + ("" if json.load(open(y))["gecerli"] else " GECERSIZ")) if os.path.exists(y) else f"HATA (kod {s.returncode})", "| kalan", len(sira) + len(calisan), flush=True)
    print("KUYRUK BITTI", flush=True)


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "is":
        tek(sys.argv[2])
    elif k == "kuyruk":
        kuyruk(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        dict(sec=sec, denetim=denetim)[k]()
