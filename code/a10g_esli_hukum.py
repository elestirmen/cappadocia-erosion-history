r"""Asama 10g: esli kosularin olculeri ve hukmu (protokol asama10\esli\PROTOKOL.txt 2-4; kosular bitmeden, hicbir sonuc gorulmeden yazildi).
Kullanim: python a10g_esli_hukum.py olc    -> esli\<ad>\olcu.json, esli\kume\<uye>.json (bitenler)
          python a10g_esli_hukum.py hukum  -> esli\hukum.txt, ikiz.csv, ova.csv, kapak.csv"""
import json
import os
import sys
from multiprocessing import Pool

os.environ["YE_G15"] = "1"
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import a10d_olcu as k10
import a9c_karsilastir as k9
from a10f_esli import A10, ES, KUME, isler

SIN = np.logspace(5, 9, 9)
W = {}


def bas():
    k10.bas()
    g = np.load(os.path.join(k10.G15, "girdi9.npz"))
    A = g["A"].astype(float)
    k = np.digitize(A, SIN) - 1
    for y in ("kuzey", "guney"):
        m = k10.V["M"][y] & (A >= SIN[0]) & (A < SIN[-1])
        W[y] = (m, k[m])
    W["T2"] = k10.V["T2"].copy()


def dere(z):
    a, o = k10.V["S0"] - z, []
    for y in ("kuzey", "guney"):
        m, k = W[y]
        d = a[m]
        o += [float(np.median(d[k == i])) if (k == i).sum() >= 50 else None for i in range(len(SIN) - 1)]
    return o


def tek(a):
    ad, zyol, yol, h = a
    if not os.path.exists(yol):
        k10.V["T2"] = W["T2"] if h == 45 else np.where(np.isfinite(W["T2"]), W["T2"] + 45 - h, W["T2"])
        z = np.load(zyol).astype(float)
        json.dump(k10.ozet(z) | dict(dere=dere(z)), open(yol, "w"))
        k10.V["T2"] = W["T2"]
    return ad, json.load(open(yol))


def olc():
    D = isler()
    os.makedirs(os.path.join(ES, "kume"), exist_ok=True)
    s = pd.read_csv(os.path.join(A10, "sonuc", "olcu.csv"))
    s = s[(s.dt == 1000) & (s.bas == "P") & s.gecerli.astype(bool)]
    g = os.path.join(k10.G15, "kare", "z_00.npy")
    i = [(u, os.path.join(KUME, u, "z_00.npy"), os.path.join(ES, "kume", u + ".json"), 45) for u in s.uye]
    i += [(f"gercek{h}", g, os.path.join(ES, "kume", f"gercek{h}.json"), h) for h in (45, 20, 55)]
    i += [(a, os.path.join(ES, a, "z_00.npy"), os.path.join(ES, a, "olcu.json"), int(D.kapak[a])) for a in D.index if os.path.exists(os.path.join(ES, a, "bitti.json")) and json.load(open(os.path.join(ES, a, "bitti.json")))["gecerli"]]
    if all(os.path.exists(a[2]) for a in i):                      # olculer kayitli: yuzeyler gerekmez
        O = dict(map(tek, i))
    else:
        with Pool(4, bas) as p:
            O = dict(p.map(tek, i, chunksize=1))
    print("olculen", len(O), "| eksik / gecersiz esli", [a for a in D.index if a not in O])
    return D, O, s.set_index("uye")


def was(a, b):
    """alcalma dagilimlarinin 1. derece Wasserstein uzakligi (m; dagilimlar 1 m aralikla), kuzey + guney"""
    return float(sum(np.abs(np.array(a[y]["F"]) - np.array(b[y]["F"])).sum() for y in ("kuzey", "guney")))


def hukum():
    D, O, S = olc()
    rg, met = np.random.default_rng(1), []
    G = O["gercek45"]
    # ---------------------------------------------------------------- E1
    tk = {}
    for u in D[D.deney == "E1"].uye.unique():
        a = {S.tarih[u]: u} | {t: u + t for t in "GOE" if t != S.tarih[u]}
        if all(x in O for x in a.values()):
            tk[u] = a
    met.append(f"E1 TARIH: tam takim {len(tk)} / 18 {sorted(tk)}")
    if len(tk) >= 15:
        ad = [tk[u][t] for u in tk for t in "GOE"]
        ta, gr = np.array([t for u in tk for t in "GOE"]), np.repeat(np.arange(len(tk)), 3)
        n = len(ad)
        M = {k: np.full((n, n), np.inf) for k in ("M1", "M2", "M3", "M4")}
        dr = np.array([[np.nan if v is None else v for v in O[a]["dere"]] for a in ad])
        ss = np.nanstd(dr, 0)
        bl = np.array([O[a]["blok"] for a in ad])
        for i in range(n):
            for j in range(n):
                if i != j:
                    M["M1"][i, j] = k9.sapma(k10.kiyas(O[ad[j]]["butun"], O[ad[i]]["butun"]))
                    M["M2"][i, j] = np.sqrt(np.nanmean(((dr[j] - dr[i]) / ss) ** 2))
                    M["M3"][i, j] = np.sqrt(((bl[j] - bl[i]) ** 2).mean())
                    M["M4"][i, j] = was(O[ad[j]], O[ad[i]])
        sat, son = [], {}
        for k, m in M.items():
            m = np.where(gr[:, None] == gr[None], np.inf, m)
            en = m.argmin(1)
            d = ta[en] == ta
            o = d.reshape(-1, 3).mean(1)
            b = [o[i].mean() for i in rg.integers(0, len(o), (2000, len(o)))]
            pr = []
            for _ in range(5000):                                   # etiketler takim icinde karistirilir (adaylarinki ve gercegin ayni etiketlemeyle)
                q = np.concatenate([rg.permutation(list("GOE")) for _ in tk])
                pr.append((q[en] == q).mean())
            p = min(1, 4 * ((np.array(pr) >= d.mean()).sum() + 1) / 5001)
            lo, hi = np.percentile(b, (2.5, 97.5))
            son[k] = (d.mean(), lo, p)
            met.append(f"  {k}: dogru {d.sum()}/{n} = {d.mean():.2f} [{lo:.2f}, {hi:.2f}], p x 4 {p:.4f} | tarih basina " + ", ".join(f"{t} {d[ta == t].sum()}/{len(tk)}" for t in "EOG")
                       + f" | 5,2'ye karsi otekiler {((ta[en] == 'E') == (ta == 'E')).mean():.2f}")
            sat += [dict(olcu=k, gercek=a, tarih=t, bulunan=ad[e], bulunan_tarih=ta[e], uzaklik=m[i, e]) for i, (a, t, e) in enumerate(zip(ad, ta, en))]
        pd.DataFrame(sat).to_csv(os.path.join(ES, "ikiz.csv"), index=False)
        ok = [k for k, (a, l, p) in son.items() if a >= .8 and l > .6]
        kis = [k for k, (a, l, p) in son.items() if l > 1 / 3 and p < .05]
        H = "OKUNUYOR" if ok else "KISMEN" if kis else "OKUNMUYOR"
        met.append(f"  HUKUM E1: {H} {ok or kis}")
        for a, b in (("G", "O"), ("O", "E"), ("G", "E")):
            k = [k10.kiyas(O[tk[u][a]]["butun"], O[tk[u][b]]["butun"]) for u in tk]
            met.append(f"  ayni ayar, tarih {a} - {b}: sapma ortancasi {np.median([k9.sapma(x) for x in k]):.2f}; 5/5 icinde kalan cift {sum(sum(k9.gecer(x)) == 5 for x in k)}/{len(k)}")
        if ok:
            tum = [u for u in S.index] + [a for a in D.index if a in O and D.kapak[a] == 45]
            tt = {u: S.tarih[u] for u in S.index} | D.tarih.to_dict()
            for k in ok:
                if k == "M1":
                    v = {a: k9.sapma(k10.kiyas(O[a]["butun"], G["butun"])) for a in tum}
                elif k == "M2":
                    f = lambda a: np.array([np.nan if x is None else x for x in O[a]["dere"]])
                    v = {a: np.sqrt(np.nanmean(((f(a) - f("gercek45")) / ss) ** 2)) for a in tum}
                elif k == "M4":
                    v = {a: was(O[a], G) for a in tum}
                else:
                    v = {a: np.sqrt(((np.array(O[a]["blok"]) - np.array(G["blok"])) ** 2).mean()) for a in tum}
                e8 = sorted(v, key=v.get)[:8]
                c = pd.Series([tt[a] for a in e8]).value_counts()
                met.append(f"  GERCEK ARAZI {k}: en yakin 8 " + ", ".join(f"{a} ({tt[a]}, {v[a]:.2f})" for a in e8) + " -> " + (f"TARIH ADAYI {c.index[0]}" if c.iloc[0] >= 7 else "aday yok"))
    y5 = [a for a in D.index if a in O and D.kapak[a] == 45 and sum(k9.gecer(k10.kiyas(O[a]["butun"], G["butun"]))) == 5]
    met.append(f"  yeni kosularda gercek araziyle 5/5 gecen: {y5}")
    # ---------------------------------------------------------------- E2
    sat = []
    for a in D[D.deney == "E2"].index:
        if a not in O:
            continue
        u = D.uye[a]
        c, s = (a, u) if D.ova[a] == "coken" else (u, a)
        x = {k: k10.kiyas(O[v]["guney"], G["guney"]) for k, v in (("c", c), ("s", s))}
        z = {k: k10.kiyas(O[v]["butun"], G["butun"]) for k, v in (("c", c), ("s", s))}
        sat.append(dict(uye=u, tarih=D.tarih[a], sabit=O[s]["guney"]["alcalma"], coken=O[c]["guney"]["alcalma"], fark=O[c]["guney"]["alcalma"] / O[s]["guney"]["alcalma"] - 1, sapma_sabit=k9.sapma(x["s"]), sapma_coken=k9.sapma(x["c"]),
                        butun_sapma_sabit=k9.sapma(z["s"]), butun_sapma_coken=k9.sapma(z["c"]), gecen_sabit=sum(k9.gecer(z["s"])), gecen_coken=sum(k9.gecer(z["c"]))))
    E = pd.DataFrame(sat)
    if len(E):
        E.round(3).to_csv(os.path.join(ES, "ova.csv"), index=False)
        f = E.fark.to_numpy()
        b = np.percentile([np.median(f[i]) for i in rg.integers(0, len(f), (2000, len(f)))], (2.5, 97.5))
        p = wilcoxon(f).pvalue
        met += [f"E2 OVA ({len(E)} cift): guneyde alcalma coken / sabit - 1 ortanca {100 * np.median(f):.0f}% [{100 * b[0]:.0f}, {100 * b[1]:.0f}], Wilcoxon p {p:.4f} -> " + ("ONEMLI" if np.median(f) <= -.2 and p < .05 else "onemli degil"), E.round(2).to_string(index=False)]
    # ---------------------------------------------------------------- E3
    sat = []
    for a in D[D.deney == "E3"].index:
        if a in O:
            u = D.uye[a]
            x, y = k10.kiyas(O[u]["butun"], G["butun"]), k10.kiyas(O[a]["butun"], O[f"gercek{D.kapak[a]}"]["butun"])
            sat.append(dict(uye=u, kapak=D.kapak[a], gecen=sum(k9.gecer(x)), gecen_yeni=sum(k9.gecer(y)), sapma=k9.sapma(x), sapma_yeni=k9.sapma(y)) | {k + "_yeni": v for k, v in y.items()})
    K = pd.DataFrame(sat)
    if len(K):
        K.round(3).to_csv(os.path.join(ES, "kapak.csv"), index=False)
        bag = ((K.gecen - K.gecen_yeni).abs() >= 2) | ((K.sapma - K.sapma_yeni).abs() > .5)
        met += ["E3 KAPAK KALINLIGI: " + ("SONUC KAPAK KALINLIGINA BAGLI" if bag.any() else "bagli degil") + (" | 5/5 GECEN VAR" if (K.gecen_yeni == 5).any() else " | 5/5 gecen yok"), K.round(2).to_string(index=False)]
    open(os.path.join(ES, "hukum.txt"), "w", encoding="utf-8").write("\n".join(met) + "\n")
    print("\n".join(met))


if __name__ == "__main__":
    dict(olc=olc, hukum=hukum)[sys.argv[1]]()
