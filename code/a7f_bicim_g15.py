r"""Asama 7f: bicim sinamasinin GEM-15 + IHA yuzeyi ve U ile yinelenmesi (protokol asama10\esli\PROTOKOL.txt 5, F1 ve F3; sonuc gorulmeden yazildi).
Kullanim: python -X utf8 a7f_bicim_g15.py -> asama7\bicim_g15.txt"""
import os

os.environ["YE_G15"] = "1"
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import a7b_sinama as a7
from a10c_hacim import CIK, G15, u20

oz = []


def yaz(s):
    oz.append(s)
    print(s, flush=True)


def olc(eg, x, tb, y):
    q = a7.beceri(x, y, a7.tahmin(eg, x, y, "D2"), tb[y].mean())
    r = np.percentile(a7.boot(q, np.random.default_rng(1)), (2.5, 97.5))
    return 1 - q.m.sum() / q.o.sum(), *r


def main():
    P = pd.read_csv(os.path.join(a7.A7, "pencere.csv"), low_memory=False)
    Z = np.load(os.path.join(G15, "kare", "z_00.npy")).astype(float)
    U = u20(np.load(os.path.join(CIK, "hazir.npz"))["U"])
    A = np.load(os.path.join(G15, "girdi9.npz"))["A"]
    gy, gx = np.gradient(Z, 20.0)
    blok = lambda a: a[150:3250, 150:2140].reshape(310, 10, 199, 10).swapaxes(1, 2).reshape(310 * 199, 100)
    b = blok(Z)
    G = P[["i", "j", "E", "N", "egitim", "uzak", "kume", "pafta", "blok1", "bolge_iha"]].copy()
    k = (P.i * 199 + P.j).to_numpy()
    G["D2"], G["egim_med"] = np.median(blok(np.maximum(U - Z, 0)), 1)[k], np.median(blok(np.degrees(np.arctan(np.hypot(gx, gy)))), 1)[k]
    G["rolyef_l"] = np.log(np.maximum(b.max(1) - b.min(1), 1))[k]
    uz = ndi.distance_transform_edt(~(A >= 5e7)) * 20
    G["ana_uz"] = blok(uz).min(1)[k]
    P["ana_uz"] = G.ana_uz
    s = P.uzak.astype(bool) & (P.kume == "ana")
    yaz(f"iki yuzeyin pencere olculeri (yeni alan): D2 ortanca mutlak fark {np.median(np.abs(G.D2 - P.D2)[s]):.1f} m, r {np.corrcoef(G.D2[s], P.D2[s])[0, 1]:.3f}; egim r {np.corrcoef(G.egim_med[s], P.egim_med[s])[0, 1]:.3f}; rolyef r {np.corrcoef(G.rolyef_l[s], P.rolyef_l[s])[0, 1]:.3f}")
    for ad, T in (("GLO-30, E2 (protokoldeki)", P), ("GEM-15 + IHA, U", G)):
        eg, x = T[T.egitim.astype(bool)], T[T.uzak.astype(bool) & (T.kume == "ana") & (T.D2 >= 20)]
        tut = []
        for y in ("egim_med", "rolyef_l"):
            r = olc(eg, x.reset_index(drop=True), eg[eg.D2 >= 20], y)
            pf = [olc(eg, x[x.pafta == p].reset_index(drop=True), eg[eg.D2 >= 20], y)[0] for p, n in x.pafta.value_counts().items() if n >= 100]
            tut.append(r[1] > 0 and np.mean(np.array(pf) > 0) >= 2 / 3)
            yaz(f"F1 {ad}: {y} n {len(x)} beceri {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}], pafta {sum(q > 0 for q in pf)}/{len(pf)}")
        yaz(f"   HUKUM: {'TASINIYOR' if all(tut) else 'TASINMIYOR' if not any(tut) else 'KISMEN'}")
        for y in ("egim_med", "rolyef_l"):
            for b_ in ("Damsa_guney", "Karlik"):
                q = T[T.bolge_iha.isin(["Damsa_guney", "Karlik", "Bati"]) & (T.D2 >= 20) & (P.gecerli_iha == 1) & (P.guven_bilinen >= .5) & (P.guven >= .5)]
                e = q[q.bolge_iha != b_]
                r = olc(e, q[q.bolge_iha == b_].reset_index(drop=True), e, y)
                yaz(f"   komsu {b_} {y}: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
        e3, x3 = eg[eg.ana_uz <= 1500], x[x.ana_uz <= 1500]
        for y in ("egim_med", "rolyef_l"):
            r = olc(e3, x3.reset_index(drop=True), e3[e3.D2 >= 20], y)
            yaz(f"F3 {ad}, ana vadiye <= 1,5 km: {y} egitim {len(e3)}, sinama {len(x3)}: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
    open(os.path.join(a7.A7, "bicim_g15.txt"), "w", encoding="utf-8").write("\n".join(oz) + "\n")


if __name__ == "__main__":
    main()
