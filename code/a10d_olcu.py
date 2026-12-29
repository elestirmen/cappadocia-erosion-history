r"""Asama 10d: kume olculeri ve hukum S1-S4 (protokol asama10\OKUBENI.txt 3-4; kume kosulari bitmeden, sonuc gorulmeden yazildi).
Kullanim: python a10d_olcu.py olc    -> kume\<uye>\olcu.json (biten uyeler) ve sonuc\olcu.csv
          python a10d_olcu.py hukum  -> sonuc\hukum.txt, ikiz.csv, etken.csv"""
import csv
import json
import os
import sys
from multiprocessing import Pool

os.environ["YE_G15"] = "1"
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import a9c_karsilastir as k9
from ortak import KOK

G15, A10 = os.path.join(KOK, "asama9", "g15"), os.path.join(KOK, "asama10")
KUME, SON = os.path.join(A10, "kume"), os.path.join(A10, "sonuc")
YER, B = ("butun", "kuzey", "guney"), ("B1", "B2", "B3", "B4", "B5")
PAR = ["K_tuf", "oran_kapak", "esik_kapak", "E_tuf", "yamac_esik", "yayinim_kat"]
q = np.linspace(-50, 700, 751)
V = {}


def bas():
    d, g = np.load(os.path.join(G15, "girdi20.npz")), np.load(os.path.join(G15, "girdi9.npz"))
    m, kz = d["guven"] & d["talep"], np.load(os.path.join(G15, "kuzey.npy"))
    V.update(S0=g["S0"].astype(float), T2=g["T2"].astype(float), M=dict(butun=m, kuzey=m & kz, guney=m & ~kz))
    m_ = V["M"]["butun"]
    bl = (np.arange(k9.R) // 100)[:, None] * 1000 + (np.arange(k9.C) // 100)[None]
    _, ti = np.unique(bl[m_], return_inverse=True)
    V.update(ti=ti, say=np.bincount(ti))


def ozet(z):
    """bir yuzeyin uc alanda olculeri; dagilim q kotlarinda birikimli"""
    s = {}
    for ad, w in V["M"].items():
        o = k9.olcu(z, V["S0"], V["T2"], w)
        D = o.pop("D")
        s[ad] = {k: float(v) for k, v in o.items()} | {"F": (np.searchsorted(np.sort(D), q, "right") / len(D)).tolist()}
    D = (V["S0"] - z)[V["M"]["butun"]]
    s["blok"] = (np.bincount(V["ti"], D) / V["say"])[V["say"] >= 5000].tolist()
    return s


def oku(ad):
    yol = os.path.join(KUME, ad, "olcu.json")
    if not os.path.exists(yol):
        s = ozet(np.load(os.path.join(KUME, ad, "z_00.npy")).astype(float))
        json.dump(s, open(yol, "w"))
    return ad, json.load(open(yol))


def kiyas(o, g):
    return dict(B1=o["alcalma"] / g["alcalma"], B2=o["kornis"] - g["kornis"], B3=float(np.abs(np.array(o["F"]) - np.array(g["F"])).max()), B4=o["egim"] / g["egim"], B5=o["rolyef"] / g["rolyef"])


def topla(adlar=None):
    os.makedirs(SON, exist_ok=True)
    adlar = adlar or sorted(a for a in os.listdir(KUME) if os.path.exists(os.path.join(KUME, a, "bitti.json")))
    yg = os.path.join(SON, "gercek.json")
    if not os.path.exists(yg):
        bas()
        json.dump(ozet(np.load(os.path.join(G15, "kare", "z_00.npy")).astype(float)), open(yg, "w"))
    G = json.load(open(yg))
    if all(os.path.exists(os.path.join(KUME, a, "olcu.json")) for a in adlar):   # olculer kayitli: yuzeyler gerekmez
        return G, dict(map(oku, adlar))
    with Pool(6, bas) as p:
        O = dict(p.map(oku, adlar))
    return G, O


def olc():
    G, O = topla()
    U = {u["uye"]: u for u in csv.DictReader(open(os.path.join(A10, "uyeler.csv"), encoding="utf-8"))}
    sat = []
    for a, o in O.items():
        j = json.load(open(os.path.join(KUME, a, "bitti.json")))
        s = dict(ad=a, **U[a[:3]], dt=j["dt"], bas=j["bas"], gecerli=j["gecerli"])
        for y in YER:
            b = kiyas(o[y], G[y])
            s |= {f"{y}_{k}": round(v, 4) for k, v in b.items()} | {f"{y}_gecen": sum(k9.gecer(b)), f"{y}_sapma": round(k9.sapma(b), 4), f"{y}_alcalma": round(o[y]["alcalma"], 2)}
        s["Y1"] = round(float(spearmanr(o["blok"], G["blok"])[0]), 3)
        sat.append(s)
    pd.DataFrame(sat).to_csv(os.path.join(SON, "olcu.csv"), index=False)
    print("uye", len(sat), "gecersiz", [s["ad"] for s in sat if not s["gecerli"]])


def wilson(k, n, z=1.96):
    p = k / n
    return (p + z * z / 2 / n - z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (1 + z * z / n)


def kismi(X, y):
    """kismi sira ilintisi: her sutun icin, otekilerin dogrusal etkisi cikarilmis siralar"""
    X = np.apply_along_axis(rankdata, 0, X)
    y = rankdata(y)
    X, y = (X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std()
    P = np.linalg.pinv(np.corrcoef(np.c_[X, y].T))
    return -P[:-1, -1] / np.sqrt(np.diag(P)[:-1] * P[-1, -1])


def hukum():
    G, O = topla()
    T = pd.read_csv(os.path.join(SON, "olcu.csv"))
    T = T[(T.dt == 1000) & (T.bas == "P") & T.gecerli].reset_index(drop=True)
    rg = np.random.default_rng(1)
    met = [f"gecerli uye {len(T)} / 72"]
    ha = json.load(open(os.path.join(A10, "hacim", "hacim.json")))
    # B1 belirsizligi (5.5): gercek alcalmanin %5 / %95'i ile
    belirsiz = {}
    for y in YER:
        a = T[f"{y}_alcalma"].to_numpy()
        k = [(a / v >= .7) & (a / v <= 1.3) for v in (ha[y]["alcalma_merkez"], ha[y]["alcalma"][0], ha[y]["alcalma"][2])]
        belirsiz[y] = (k[0] != k[1]) | (k[0] != k[2])
        T[f"{y}_enaz"], T[f"{y}_encok"] = (T[f"{y}_gecen"] - k[0] + np.array(f(k)) for f in (lambda v: np.min(v, 0), lambda v: np.max(v, 0)))
    met.append("B1 karari gercek alcalmanin belirsizligiyle degisen uye: " + ", ".join(f"{y} {belirsiz[y].sum()} ({' '.join(T.ad[belirsiz[y]])})" for y in YER))
    for et, s in (("merkez", "gecen"), ("en temkinli B1 okumasi", "enaz"), ("en hosgorulu B1 okumasi", "encok")):
        a5 = T[f"butun_{s}"] == 5
        iki = a5 & (T[f"kuzey_{s}"] >= 4) & (T[f"guney_{s}"] >= 4)
        met.append(f"S1 ({et}): " + ("URETIYOR" if iki.any() else "YALNIZ TOPLAMDA" if a5.any() else "URETMIYOR") + f" | 5/5 uye {a5.sum()} {list(T.ad[a5])}, iki yari kosuluyla {iki.sum()} {list(T.ad[iki])}")
    met.append("   gecen olcut sayisi dagilimi (0-5): " + "; ".join(f"{y} " + "/".join(str(int((T[f'{y}_gecen'] == k).sum())) for k in range(6)) for y in YER) + f"; iki yarida da >= 4: {int(((T.kuzey_gecen >= 4) & (T.guney_gecen >= 4)).sum())}")
    # S2
    tas = []
    for a, b in (("kuzey", "guney"), ("guney", "kuzey")):
        i = T[f"{a}_sapma"].idxmin()
        sr = int((T[f"{b}_sapma"] < T[f"{b}_sapma"][i]).sum()) + 1
        tas.append(T[f"{b}_gecen"][i] >= 4)
        met.append(f"S2 secim {a} -> {T.ad[i]} ({T.tarih[i]}, {T.ova[i]}; {T[f'{a}_gecen'][i]}/5, sapma {T[f'{a}_sapma'][i]:.2f}); {b}: {T[f'{b}_gecen'][i]}/5, sapma {T[f'{b}_sapma'][i]:.2f}, sira {sr} / {len(T)}")
    kn, gn = T.kuzey_sapma.to_numpy(), T.guney_sapma.to_numpy()
    bo = [spearmanr(kn[i], gn[i])[0] for i in rg.integers(0, len(T), (2000, len(T)))]
    r, al, us = spearmanr(kn, gn)[0], *np.percentile(bo, (2.5, 97.5))
    met.append(f"S2 HUKUM: " + ("TASINIYOR" if all(tas) else "YON BILGISI VAR" if al > 0 else "TASINMIYOR") + f" | sapma(kuzey) - sapma(guney) Spearman {r:.2f} [{al:.2f}, {us:.2f}]")
    # S3 ikiz
    n = len(T)
    M = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                M[i, j] = k9.sapma(kiyas(O[T.ad[j]]["butun"], O[T.ad[i]]["butun"]))
    en = M.argmin(1)
    dt = int((T.tarih.to_numpy()[en] == T.tarih.to_numpy()).sum())
    do = int((T.ova.to_numpy()[en] == T.ova.to_numpy()).sum())
    a_tut = wilson(dt, n) > 1 / 3
    met.append(f"S3a ikiz: tarih dogru {dt}/{n} = {dt / n:.2f} (Wilson alt {wilson(dt, n):.2f}; sans 0,33) -> {'tutuyor' if a_tut else 'TUTMUYOR'}; ova {do}/{n} = {do / n:.2f} (alt {wilson(do, n):.2f}; sans 0,50); "
               + "; ".join(f"{p} {spearmanr(T[p], T[p].to_numpy()[en])[0]:.2f}" for p in PAR))
    pd.DataFrame(dict(gercek=T.ad, bulunan=T.ad.to_numpy()[en], sapma=M.min(1))).to_csv(os.path.join(SON, "ikiz.csv"), index=False)
    s8 = T.nsmallest(8, "butun_sapma")
    say = s8.tarih.value_counts()
    met.append("S3b en iyi 8: " + ", ".join(f"{a} ({t}, {o}, {g}/5, {s:.2f})" for a, t, o, g, s in zip(s8.ad, s8.tarih, s8.ova, s8.butun_gecen, s8.butun_sapma)))
    met.append("S3 HUKUM: " + ("TARIH OKUNAMIYOR" if (not a_tut or len(say) == 3) else "TARIH ADAYI VAR " + say.index[0] if len(say) == 1 else "ZAYIF"))
    # S4
    X = np.c_[T.tarih.map(dict(G=2.7, O=3.5, E=5.2)), (T.ova == "coken").astype(float), T[PAR]]
    adl, sat = ["sure", "ova_coken"] + PAR, []
    I = rg.integers(0, n, (2000, n))
    for y in YER:
        for b in B + ("sapma",):
            v = T[f"{y}_{b}"].to_numpy(float)
            r = kismi(X, v)
            bb = np.array([kismi(X[i], v[i]) for i in I])
            lo, hi = np.percentile(bb, (2.5, 97.5), axis=0)
            sat += [dict(yer=y, olcu=b, etken=a, r=round(c, 3), alt=round(l, 3), ust=round(h, 3), belirgin=bool(abs(c) >= .3 and l * h > 0)) for a, c, l, h in zip(adl, r, lo, hi)]
    E = pd.DataFrame(sat)
    E.to_csv(os.path.join(SON, "etken.csv"), index=False)
    for y in YER:
        for b in ("B1", "sapma"):
            e = E[(E.yer == y) & (E.olcu == b)]
            met.append(f"S4 {y} {b}: " + ", ".join(f"{a} {r:+.2f}{'*' if k else ''}" for a, r, k in zip(e.etken, e.r, e.belirgin)))
    a, c, t = T.guney_alcalma.to_numpy(), (T.ova == "coken").to_numpy(), T.tarih.to_numpy()

    def fark(c):
        return np.mean([np.median(a[(t == k) & c]) / np.median(a[(t == k) & ~c]) - 1 for k in "GOE"])
    f0, say_ = fark(c), 0
    for _ in range(5000):
        p = c.copy()
        for k in "GOE":
            p[t == k] = rg.permutation(p[t == k])
        say_ += fark(p) <= f0
    pv = (say_ + 1) / 5001
    met.append(f"S4 coken ova: guneyde alcalma farki {100 * f0:+.0f} % (tek yonlu permutasyon p {pv:.4f}) -> " + ("ONEMLI" if f0 <= -.2 and pv < .05 else "onemli degil"))
    open(os.path.join(SON, "hukum.txt"), "w", encoding="utf-8").write("\n".join(met) + "\n")
    print("\n".join(met))


if __name__ == "__main__":
    dict(olc=olc, hukum=hukum)[sys.argv[1]]()
