r"""Codex on hakem raporundaki (27 Aralik 2026) sayisal iddialarin denetimi; yeni model kosusu yok, hukum degismez (kesif).
Kullanim: python -X utf8 m4_hakem_kontrol.py  -> asama10\hakem\kontrol.txt"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

import a7b_sinama as a7
from ortak import KOK

warnings.filterwarnings("ignore")
A10 = os.path.join(KOK, "asama10")
oz = []


def yaz(*k):
    oz.append(" ".join(str(x) for x in k))
    print(oz[-1], flush=True)


def main():
    rg = np.random.default_rng(1)
    o = pd.read_csv(os.path.join(A10, "sonuc", "olcu.csv"))
    T = o[(o.dt == 1000) & (o.bas == "P") & o.gecerli.astype(bool)].reset_index(drop=True)
    t = T.tarih.to_numpy()
    n = len(T)
    # 1 ikiz sinamasi
    ik = pd.read_csv(os.path.join(A10, "sonuc", "ikiz.csv"))
    en = ik.bulunan.map({u: i for i, u in enumerate(T.uye)}).to_numpy()
    d = (t[en] == t).sum()
    p = np.array([(q[en] == q).sum() for q in (rg.permutation(t) for _ in range(20000))])
    yaz(f"1 IKIZ: dogru {d}/{n}; tarih etiketi karistirilinca ortalama {p.mean() / n:.2f}, %95 {np.percentile(p, 95) / n:.2f}, p {((p >= d).sum() + 1) / 20001:.4f}")
    yaz("   sinif basina:", {k: f"{(t[en][t == k] == k).sum()}/{(t == k).sum()}" for k in "EOG"}, "| O ile G birlestirilirse", ((np.where(t == 'E', 'E', 'x')[en]) == np.where(t == 'E', 'E', 'x')).mean().round(2))
    N = {k: int((t == k).sum()) for k in "EOG"}
    yok = sum(hypergeom.pmf(0, n, N[k], 8) for k in N)
    iki = sum(hypergeom.pmf(8, n, N[k], 8) for k in N)
    yaz(f"   rastgele 8 uyede uc tarihin de bulunma olasiligi {1 - yok + iki:.3f}")
    # 2 daha zengin olculerle tarih (kesif): LOO siniflandirma
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F = np.c_[tuple(np.log(T[f"{y}_{b}"].clip(1e-3)) if b in ("B1", "B4", "B5") else T[f"{y}_{b}"] for y in ("butun", "kuzey", "guney") for b in ("B1", "B2", "B3", "B4", "B5"))]
    F = np.nan_to_num(F)
    for ad, m in (("LDA (kuculturmeli)", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))), ("rastgele orman", RandomForestClassifier(500, random_state=1, n_jobs=8))):
        for k, X in (("5 olcu, butun alan", F[:, :5]), ("15 olcu, butun + iki yari", F)):
            h = cross_val_predict(m, X, t, cv=LeaveOneOut())
            yaz(f"2 TARIH, {ad}, {k}: dogru {(h == t).mean():.2f}")
    # 3 kuzey / guney en iyi
    yaz("3 gecen olcut en cok: kuzey", T.kuzey_gecen.max(), list(T.uye[T.kuzey_gecen == T.kuzey_gecen.max()]), "| guney", T.guney_gecen.max(), list(T.uye[T.guney_gecen == T.guney_gecen.max()]))
    yaz("   B1 - B2 Spearman", round(spearmanr(T.butun_B1, T.butun_B2)[0], 3), "| B1 - B5", round(spearmanr(T.butun_B1, T.butun_B5)[0], 3))
    # 4 ova etkisi
    c = (T.ova == "coken").to_numpy()
    yaz("4 K_tuf ortancasi (1e-6): sabit", round(T.K_tuf[~c].median() * 1e6, 2), "coken", round(T.K_tuf[c].median() * 1e6, 2))
    yaz("   guneyde azalma tarih basina:", [round(100 * (np.median(T.guney_alcalma[(t == k) & c]) / np.median(T.guney_alcalma[(t == k) & ~c]) - 1)) for k in "GOE"])
    X = np.c_[np.ones(n), c, np.log(T.K_tuf), np.log(T.oran_kapak), T.esik_kapak / 100, np.log(T.E_tuf), T.yamac_esik / 10, np.log(T.yayinim_kat), t == "O", t == "E"].astype(float)
    y = np.log(T.guney_alcalma.to_numpy())
    f = lambda i: np.linalg.lstsq(X[i], y[i], rcond=None)[0][1]
    b = [f(rg.integers(0, n, n)) for _ in range(2000)]
    yaz(f"   oteki ayarlar sabit tutulunca (log dogrusal) azalma {100 * (np.exp(f(np.arange(n))) - 1):.0f}% [{100 * (np.exp(np.percentile(b, 2.5)) - 1):.0f}, {100 * (np.exp(np.percentile(b, 97.5)) - 1):.0f}]; R2 {1 - ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum():.2f}")
    # 5 vadi yeri verilmeyince alcalma
    s = pd.read_csv(os.path.join(A10, "sonuc", "saglamlik.csv"))
    s = s[s.kosu.astype(str).str.startswith("R")]
    yaz("5 vadi yeri verilmeyince alcalma degisimi %:", dict(zip(s.uye + s.kosu, (100 * (s.B1_yeni / s.B1 - 1)).round(0))))
    # 6 gizleme sinamasi: uzaklik destegi
    v = np.load(os.path.join(A10, "hacim", "diskler.npz"))["v"]
    a = v[v[:, 1] == 1]
    yaz("6 GIZLEME (ilk 300 disk): en uzak hucre", a[:, 7].max(), "m;", {f">= {m}": (int((a[:, 7] >= m).sum()), len(np.unique(a[a[:, 7] >= m, 0]))) for m in (1500, 2000, 2250, 2500, 2750)}, "(hucre, disk)")
    k = v[v[:, 1] == 2]
    from a10c_hacim import XQ, YQ
    ma = {q: (XQ[int(np.median(a[a[:, 0] == q, 3])), int(np.median(a[a[:, 0] == q, 4]))], YQ[int(np.median(a[a[:, 0] == q, 3])), int(np.median(a[a[:, 0] == q, 4]))]) for q in np.unique(a[:, 0])}
    A = np.array(list(ma.values()))
    dk = [np.hypot(*(A - np.array([XQ[int(np.median(k[k[:, 0] == q, 3])), int(np.median(k[k[:, 0] == q, 4]))], YQ[int(np.median(k[k[:, 0] == q, 3])), int(np.median(k[k[:, 0] == q, 4]))]])).T).min() for q in np.unique(k[:, 0])]
    yaz(f"   denetim disklerinin en yakin ilk diske uzakligi: ortanca {np.median(dk):.0f} m, en cok {np.max(dk):.0f} m (ilinti uzunlugu 3 939 m)")
    # 7 yeni alan: esik, blok, D kapsami
    P = pd.read_csv(os.path.join(a7.A7, "pencere.csv"), low_memory=False)
    eg, S = P[P.egitim.astype(bool)], P[P.uzak.astype(bool) & (P.kume == "ana")]
    P["blok5"] = (P.i // 25).astype(str) + "_" + (P.j // 25).astype(str)
    for e in (10, 20, 30, 40, 60):
        x = S[S.D2 >= e].reset_index(drop=True)
        r = []
        for y_ in ("egim_med", "rolyef_l"):
            q = a7.beceri(x, y_, a7.tahmin(eg, x, y_, "D2"), eg[eg.D2 >= e][y_].mean())
            w = a7.boot(q, np.random.default_rng(1))
            r.append(f"{1 - q.m.sum() / q.o.sum():+.2f} [{np.percentile(w, 2.5):+.2f}, {np.percentile(w, 97.5):+.2f}]")
        yaz(f"7 YENI ALAN esik {e} m, n {len(x)}: egim {r[0]} | rolyef {r[1]}")
    x = S[S.D2 >= 20].reset_index(drop=True)
    for ad, m in (("2 km", 10), ("5 km", 25)):
        x["blok1"] = (x.i // m).astype(str) + "_" + (x.j // m).astype(str)
        r = []
        for y_ in ("egim_med", "rolyef_l"):
            w = a7.boot(a7.beceri(x, y_, a7.tahmin(eg, x, y_, "D2"), eg[eg.D2 >= 20][y_].mean()), np.random.default_rng(1))
            r.append(f"[{np.percentile(w, 2.5):+.2f}, {np.percentile(w, 97.5):+.2f}]")
        yaz(f"   blok {ad} ({x.blok1.nunique()} blok): egim {r[0]} | rolyef {r[1]}")
    for ad, q in (("yalniz asinmis pencerelerle ogrenilirse", eg[eg.D2 >= 20]),):
        yaz("   " + ad, [round(float(1 - (lambda z: z.m.sum() / z.o.sum())(a7.beceri(x, y_, a7.tahmin(q, x, y_, "D2"), q[y_].mean()))), 2) for y_ in ("egim_med", "rolyef_l")])
    os.makedirs(os.path.join(A10, "hakem"), exist_ok=True)
    open(os.path.join(A10, "hakem", "kontrol.txt"), "w", encoding="utf-8").write("\n".join(oz) + "\n")


if __name__ == "__main__":
    main()
