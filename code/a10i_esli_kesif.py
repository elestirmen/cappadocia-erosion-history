r"""Asama 10i: esli kosularin sonucu goruldukten SONRA bakilanlar (KESIF; hukme girmez). 28 Aralik 2026.
Kullanim: python -X utf8 a10i_esli_kesif.py -> esli\kesif.txt"""
import os
import warnings

import numpy as np
import pandas as pd

import a10d_olcu as k10
import a9c_karsilastir as k9
from a10g_esli_hukum import ES, olc, was

warnings.filterwarnings("ignore")
oz = []


def yaz(s):
    oz.append(s)
    print(s, flush=True)


def main():
    D, O, S = olc()
    G = O["gercek45"]
    i = pd.read_csv(os.path.join(ES, "ikiz.csv"))
    for k, q in i.groupby("olcu"):
        yaz(f"karisiklik {k} (satir gercek E/O/G, sutun bulunan E/O/G): " + str(pd.crosstab(q.tarih, q.bulunan_tarih).reindex(index=list("EOG"), columns=list("EOG"), fill_value=0).to_numpy().tolist()))
    p = i.pivot(index="gercek", columns="olcu", values="bulunan_tarih")
    t = i.drop_duplicates("gercek").set_index("gercek").tarih
    ay = p.nunique(axis=1) == 1
    yaz(f"dort olcu ayni tarihi verirse: {ay.sum()}/54 durum, dogru {(p[ay].iloc[:, 0] == t[p[ay].index]).mean():.2f}; en az uc olcu ayni: "
        + str((lambda m: (len(m), round(float((m == t[m.index]).mean()), 2)))(p[(p.apply(lambda r: r.value_counts().iloc[0], axis=1) >= 3)].apply(lambda r: r.value_counts().index[0], axis=1))))
    tum = list(S.index) + [a for a in D.index if a in O and D.kapak[a] == 45]
    tt = S.tarih.to_dict() | D.tarih.to_dict()
    f = lambda a: np.array([np.nan if x is None else x for x in O[a]["dere"]])
    e1 = [a for u in D[D.deney == "E1"].uye.unique() for a in [u] + list(D.index[(D.uye == u) & (D.deney == "E1")])]
    ss = np.nanstd([f(a) for a in e1], 0)
    U = {"M1": lambda a: k9.sapma(k10.kiyas(O[a]["butun"], G["butun"])), "M2": lambda a: np.sqrt(np.nanmean(((f(a) - f("gercek45")) / ss) ** 2)),
         "M3": lambda a: np.sqrt(((np.array(O[a]["blok"]) - np.array(G["blok"])) ** 2).mean()), "M4": lambda a: was(O[a], G)}
    for k, u in U.items():
        for ad, kume in (("butun gecerli (114)", tum), ("yalniz 54 esli kosu", e1)):
            v = pd.Series({a: u(a) for a in kume}).sort_values()
            q = v.groupby(lambda a: tt[a]).min()
            yaz(f"GERCEK ARAZI {k}, {ad}: en yakin 8 " + ", ".join(f"{a}({tt[a]}) {x:.2f}" for a, x in v.head(8).items()) + " | tarih basina en iyi " + ", ".join(f"{a} {x:.2f}" for a, x in q.items()))
        if k != "M1":
            ik = i[i.olcu == k].uzaklik
        else:
            ik = i[i.olcu == k].uzaklik
        yaz(f"   ikizlerin en yakin adaya uzakligi: ortanca {ik.median():.2f}, %95 {ik.quantile(.95):.2f}; gercek arazinin en iyisi {min(u(a) for a in e1):.2f}")
    y = [(a, sum(k9.gecer(k10.kiyas(O[a]["butun"], G["butun"]))), sum(k9.gecer(k10.kiyas(O[a]["kuzey"], G["kuzey"]))), sum(k9.gecer(k10.kiyas(O[a]["guney"], G["guney"])))) for a in tum]
    yaz("gercek araziye 4/5: " + str([q for q in y if q[1] >= 4]) + " | kuzeyde en cok " + str(max(q[2] for q in y)) + " guneyde en cok " + str(max(q[3] for q in y)))
    open(os.path.join(ES, "kesif.txt"), "w", encoding="utf-8").write("\n".join(oz) + "\n")


if __name__ == "__main__":
    main()
