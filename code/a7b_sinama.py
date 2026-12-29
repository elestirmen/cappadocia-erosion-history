r"""Asama 7b: genis alanda kapak zarfi, D2 ve uzay-zaman ikamesinin bagimsiz sinamasi (protokol asama7\OKUBENI.txt 0).

Girdi: asama7\yuzey10.npz (a7a), asama3\pencere.csv (egitim pencereleri, IHA olculeri; yalniz okunur), paftalar.csv
Cikti asama7\: zarf50.npz, pencere.csv, onkosul.csv, sinama.csv, ozet.txt, D2_10m.tif
"""
import csv
import json
import os

import numpy as np
import pandas as pd
import rasterio
import statsmodels.formula.api as smf
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from a1c_plato import egilim, egilim_uydur
from a1d_zarf import disk
from ortak import KOK

A7 = os.path.join(KOK, "asama7")
PIRO = {"plp", "m3plp", "m3p"}
KARSI = {"m3b", "m3a", "m3q", "Qa", "m2b", "?5", "?5-6", "ol", "olm1", "mr"}
OLCU = {"egim_med": "egim ortancasi", "rolyef_l": "log rolyef", "hi": "hipsometri", "tepe_pay": "duz tepe",
        "taban_pay": "duz taban"}


def zarf(g, Z, eg, B, simge):
    """kapak noktalari ve E2 (50 m'de hesaplanip 10 m'ye ara degerlenir)"""
    R, C = Z.shape
    xs, ys = g["x0"] + (np.arange(C) + .5) * 10, g["y0"] - (np.arange(R) + .5) * 10
    mn, mx = ndi.minimum_filter(Z, 201), ndi.maximum_filter(Z, 201)
    ust = (eg < 8) & ((Z - mn) / np.maximum(mx - mn, 1) >= 0.75)
    var = [np.isin(B, [i for i, s in simge.items() if s in k]) for k in ({"plp"}, {"plp", "m3pl"}, {"m3p", "m3plp"})]
    EE, NN = np.meshgrid(xs, ys)
    m = (ust & var[0] & (NN < 4274000))[::3, ::3]
    t = egilim_uydur(EE[::3, ::3][m], NN[::3, ::3][m], Z[::3, ::3][m])
    T = egilim(t, EE, NN).astype(np.float32)
    f = np.abs(Z - T)
    k = ust & ((var[1] & (f < 40)) | (var[2] & (f < 30)))
    k = ndi.binary_opening(k, iterations=1)
    lbl, _ = ndi.label(k)
    k &= np.bincount(lbl.ravel())[lbl] >= 200
    mxk = ndi.maximum_filter(np.where(k, Z, -1e4)[::5, ::5], footprint=disk(10))  # 500 m, 50 m izgarada
    k &= Z >= np.repeat(np.repeat(mxk, 5, 0), 5, 1)[:R, :C] - 40
    sub = np.zeros_like(k)
    sub[::3, ::3] = True
    pm = k & sub
    pe, pn, pz = EE[pm], NN[pm], Z[pm]
    r = pz - egilim(t, pe, pn)
    xq, yq = g["x0"] + (np.arange(C // 5) + .5) * 50, g["y0"] - (np.arange(R // 5) + .5) * 50
    EQ, NQ = np.meshgrid(xq, yq)
    d, j = cKDTree(np.c_[pe, pn]).query(np.c_[EQ.ravel(), NQ.ravel()], k=24, distance_upper_bound=3000, workers=-1)
    ok = np.isfinite(d)
    w = np.where(ok, 1 / np.maximum(d, 10.) ** 2, 0)
    art = (w * np.where(ok, r[np.minimum(j, len(r) - 1)], 0)).sum(1) / (w.sum(1) + 1 / 3000. ** 2)
    E50 = (egilim(t, EQ, NQ) + art.reshape(EQ.shape)).astype(np.float32)
    # 50 m -> 10 m: hucre merkezleri (10 m i) = 5 i50 + 2
    ii, jj = (np.arange(R) - 2) / 5, (np.arange(C) - 2) / 5
    E2 = np.empty_like(Z)
    for a in range(0, R, 500):
        I, J = np.meshgrid(ii[a:a + 500], jj, indexing="ij")
        E2[a:a + 500] = ndi.map_coordinates(E50, [I, J], order=1, mode="nearest")
    dK = ndi.distance_transform_edt(~k) * 10
    D2 = np.maximum(E2 - Z, 0).astype(np.float32)
    guven = (dK <= 3000) & (Z - E2 <= 20)
    np.savez_compressed(os.path.join(A7, "zarf50.npz"), E50=E50, kapak=k, guven=guven)
    with rasterio.open(os.path.join(A7, "D2_10m.tif"), "w", driver="GTiff", height=R, width=C, count=1, dtype="float32",
                       crs="EPSG:32636", transform=from_origin(g["x0"], g["y0"], 10, 10), compress="deflate",
                       nodata=-9999) as s:
        s.write(np.where(guven, D2, -9999).astype(np.float32), 1)
    print(f"egilim MAD {t['s_mad']:.1f} m, artik p5/p95 {t['r_p05']:.0f}/{t['r_p95']:.0f}; kapak {k.sum() / 1e4:.1f} km2")
    return D2, guven, k, t


def tablo(g, Z, eg, B, tal, D2, guven, kapak, simge):
    nr, nc = g["nr"], g["nc"]

    def blok(a):
        return a.reshape(nr, 20, nc, 20).swapaxes(1, 2).reshape(nr, nc, 400)
    mn1, mx1 = ndi.minimum_filter(Z, 101), ndi.maximum_filter(Z, 101)
    mn5, mx5 = ndi.minimum_filter(Z, 501), ndi.maximum_filter(Z, 501)
    r1 = mx1 - mn1
    p1, p5 = (Z - mn1) / np.maximum(r1, 1e-3), (Z - mn5) / np.maximum(mx5 - mn5, 1e-3)
    tepe = (eg < 8) & np.where(r1 >= 30, p1 >= .75, p5 >= .6)
    taban = (eg < 5) & np.where(r1 >= 30, p1 <= .25, p5 < .4)
    Ey = ndi.gaussian_filter(ndi.maximum_filter(Z[::2, ::2], footprint=disk(50)), 25)
    Dy = np.maximum(np.repeat(np.repeat(Ey, 2, 0), 2, 1) - Z, 0)
    b = blok(Z)
    en, ed = b.max(-1), b.min(-1)
    J, I = np.meshgrid(np.arange(nc), np.arange(nr))
    t = pd.DataFrame({"i": I.ravel(), "j": J.ravel()})
    t["E"], t["N"] = g["x0"] + (t.j + .5) * 200, g["y0"] - (t.i + .5) * 200
    sut = dict(egim_med=np.median(blok(eg), -1), rolyef=en - ed, hi=(b.mean(-1) - ed) / np.maximum(en - ed, 1e-3),
               tepe_pay=blok(tepe).mean(-1), taban_pay=blok(taban).mean(-1), D2=np.median(blok(D2), -1),
               D_yerel=np.median(blok(Dy), -1), kot=np.median(b, -1), guven=blok(guven).mean(-1),
               kapak=blok(kapak).sum(-1), talep=blok(tal).mean(-1))
    for k, v in sut.items():
        t[k] = v.ravel()
    t["rolyef_l"] = np.log(t.rolyef.clip(1))
    bb = blok(B)
    pay = {s: np.isin(bb, [i for i, q in simge.items() if q == s]).mean(-1).ravel() for s in set(simge.values())}
    t["piro"] = sum(pay[s] for s in pay if s in PIRO)
    t["karsi"] = sum(pay[s] for s in pay if s in KARSI)
    P = pd.DataFrame(pay)
    t["birim"] = np.where(P.max(1) >= .5, P.idxmax(1), "karisik")
    lon, lat = Transformer.from_crs(32636, 4326, always_xy=True).transform(t.E.values, t.N.values)
    t["pafta"] = ""
    for r in csv.DictReader(open(os.path.join(KOK, "bolge", "jeoloji_talebi", "paftalar.csv"), encoding="utf-8-sig")):
        if r["durum"] != "genis_bolge":
            m = (lon >= float(r["bati"])) & (lon < float(r["dogu"])) & (lat >= float(r["guney"])) & (lat < float(r["kuzey"]))
            t.loc[m, "pafta"] = r["pafta"]
    return t


def spline(k, lo, hi):
    return f"cr({k}, df=4, lower_bound={lo}, upper_bound={hi})"


def tahmin(egit, test, y, k):
    lo, hi = float(egit[k].min()), float(egit[k].max())
    m = smf.ols(f"{y} ~ {spline(k, lo, hi)}", egit).fit()
    return m.predict(test.assign(**{k: test[k].clip(lo, hi)})).values


def beceri(test, y, tah, tb):
    q = pd.DataFrame({"b": test.blok1.values, "m": (test[y].values - tah) ** 2, "o": (test[y].values - tb) ** 2})
    return q.groupby("b")[["m", "o"]].sum()


def boot(q, rng, n=2000):
    a = q.values
    s = a[rng.integers(0, len(a), (n, len(a)))].sum(1)
    return 1 - s[:, 0] / s[:, 1]


def tavan(t, y, k="D2"):
    """sinama kumesinin kendi icinde 2 km blok 5 kat CV R2"""
    rng = np.random.default_rng(1)
    bl = t.blok2.unique()
    kat = t.blok2.map(dict(zip(bl, rng.integers(0, 5, len(bl))))).values
    th = np.full(len(t), np.nan)
    for f in range(5):
        th[kat == f] = tahmin(t[kat != f], t[kat == f], y, k)
    return 1 - ((t[y] - th) ** 2).sum() / ((t[y] - t[y].mean()) ** 2).sum()


def main():
    g = json.load(open(os.path.join(A7, "izgara.json")))
    y_ = np.load(os.path.join(A7, "yuzey10.npz"))
    Z, eg, B, tal = y_["Z"], y_["egim"], y_["B"], y_["talep"]
    simge = {int(k): v[0] for k, v in json.load(open(os.path.join(A7, "birim.json"), encoding="utf-8")).items()}
    D2, guven, kapak, _ = zarf(g, Z, eg, B, simge)
    t = tablo(g, Z, eg, B, tal, D2, guven, kapak, simge)
    # Asama 3 pencereleri (ayni hizada)
    a3 = pd.read_csv(os.path.join(KOK, "asama3", "pencere.csv"))
    a3["rolyef_l"] = np.log(a3.rolyef.clip(1))
    a3 = a3.rename(columns={k: k + "_iha" for k in ("egim_med", "rolyef", "rolyef_l", "hi", "tepe_pay", "taban_pay", "D2", "gecerli", "evre", "bolge")})
    a3["anahtar_E"], a3["anahtar_N"] = a3.E.round().astype(int), a3.N.round().astype(int)
    t["anahtar_E"], t["anahtar_N"] = t.E.round().astype(int), t.N.round().astype(int)
    t = t.merge(a3[["anahtar_E", "anahtar_N", "bolge_iha", "evre_iha", "gecerli_iha", "guven_bilinen", "egim_med_iha", "rolyef_l_iha",
                    "hi_iha", "tepe_pay_iha", "taban_pay_iha", "D2_iha"]], how="left", on=["anahtar_E", "anahtar_N"])
    t["blok1"] = (t.i // 5).astype(str) + "_" + (t.j // 5).astype(str)
    t["blok2"] = (t.i // 10).astype(str) + "_" + (t.j // 10).astype(str)
    a3an = (t.gecerli_iha == 1) & (t.guven_bilinen >= .5) & t.D2_iha.notna()
    print("Asama 3 analiz penceresi eslesen", int(a3an.sum()))
    # IHA kapsamasi: Asama 2 pencerelerinde IHA payi > 0
    o = np.load(os.path.join(KOK, "asama2", "pencere_ozellik.npz"))
    ri, rj = np.nonzero(o["gecerli"] > 0)
    iha = np.c_[float(o["x0"]) + (rj + .5) * 200, float(o["y0"]) - (ri + .5) * 200]
    t["iha_uzak"] = cKDTree(iha).query(t[["E", "N"]].values)[0]

    oz = ["ASAMA 7b GENIS ALAN SINAMASI (protokol OKUBENI 0)", ""]
    # ON KOSUL
    oz.append("ON KOSUL (Asama 3 analiz pencereleri)")
    q = t[a3an]
    ana = []
    ok = []
    for k, ad in OLCU.items():
        v = q[[k, k + "_iha"]].dropna()
        r = np.corrcoef(v[k], v[k + "_iha"])[0, 1]
        f = v[k] - v[k + "_iha"]
        ok.append(dict(olcu=k, n=len(v), r=round(r, 3), ort_fark=round(f.mean(), 3), rmse=round(np.sqrt((f ** 2).mean()), 3)))
        if r >= .8:
            ana.append(k)
        oz.append(f"  K1 {ad:16s} r {r:.3f}  ortalama fark {f.mean():+.3f}  {'gecti' if r >= .8 else 'GECMEDI'}")
    f = (q.D2 - q.D2_iha)
    rD = np.corrcoef(q.D2, q.D2_iha)[0, 1]
    k2 = f.abs().median() <= 20 and rD >= .9
    ok.append(dict(olcu="D2", n=len(q), r=round(rD, 3), ort_fark=round(f.median(), 2), rmse=round(f.abs().median(), 2)))
    oz.append(f"  K2 D2: ortanca fark {f.median():+.1f} m, ortanca mutlak fark {f.abs().median():.1f} m, r {rD:.3f}  {'gecti' if k2 else 'GECMEDI'}")
    pd.DataFrame(ok).to_csv(os.path.join(A7, "onkosul.csv"), index=False)

    gv = t.guven >= .5
    t["egitim"] = a3an & t.bolge_iha.isin(["Damsa_guney", "Karlik"]) & gv
    t["uzak"] = (t.iha_uzak >= 1000) & (t.talep >= .99) & gv
    t["kume"] = np.where(t.piro >= .5, "ana", np.where(t.karsi >= .5, "karsi", "diger"))
    t.drop(columns=["anahtar_E", "anahtar_N"]).round(4).to_csv(os.path.join(A7, "pencere.csv"), index=False)
    eg_ = t[t.egitim].reset_index(drop=True)
    tb = {y: eg_[eg_.D2 >= 20][y].mean() for y in OLCU}
    s = t[t.uzak]
    asn = s[s.D2 >= 20]
    oz += ["", f"EGITIM {len(eg_)} pencere (D2 >= 20: {(eg_.D2 >= 20).sum()}); SINAMA (IHA'dan >= 1 km, guvenli zarf) {len(s)} pencere "
           f"= {len(s) * .04:.0f} km2, asinmis {len(asn)}",
           "  kume x asinmis: " + ", ".join(f"{a} {n}" for a, n in asn.kume.value_counts().items()),
           "  ana kume birimleri: " + ", ".join(f"{a} {n}" for a, n in asn[asn.kume == 'ana'].birim.value_counts().items()),
           f"  D2 ana p10/50/90 " + "/".join(f"{v:.0f}" for v in np.percentile(asn[asn.kume == 'ana'].D2, [10, 50, 90])) +
           f"; egitim asinmis " + "/".join(f"{v:.0f}" for v in np.percentile(eg_[eg_.D2 >= 20].D2, [10, 50, 90]))]
    if not k2:
        oz.append("K2 GECMEDI: SINAMA YAPILMADI")
        open(os.path.join(A7, "ozet.txt"), "w", encoding="utf-8").write("\n".join(oz) + "\n")
        print("\n".join(oz))
        return
    rng = np.random.default_rng(1)
    satir = []

    def olc(test, y, k, ad):
        test = test.reset_index(drop=True)
        th = tahmin(eg_, test, y, k)
        q = beceri(test, y, th, tb[y])
        b = 1 - q.m.sum() / q.o.sum()
        rr = boot(q, rng)
        lo, hi = np.percentile(rr, [2.5, 97.5])
        r = np.corrcoef(th, test[y])[0, 1] if np.std(th) > 0 else np.nan
        satir.append(dict(kume=ad, olcu=y, koord=k, n=len(test), beceri=round(b, 3), alt95=round(lo, 3), ust95=round(hi, 3),
                          r=round(r, 3), sapma=round(float((th - test[y]).mean()), 3), taban=round(tb[y], 3)))
        return b, lo, hi, r, rr

    A, Kr = asn[asn.kume == "ana"], asn[asn.kume == "karsi"]
    paf = [p for p, n in A.pafta.value_counts().sort_index().items() if n >= 100]
    huk = {}
    oz += ["", "SINAMA, beceri [%95] (r = tahmin - gozlem ilintisi); egitim Damsa guney + Karlik"]
    for y, ad in OLCU.items():
        b, lo, hi, r, rr = olc(A, y, "D2", "ana")
        bk, lk, hk, rk, rrk = olc(Kr, y, "D2", "karsi")
        fl, fh = np.percentile(rr - rrk, [2.5, 97.5])
        pb = {p: olc(A[A.pafta == p], y, "D2", "ana_" + p)[0] for p in paf}
        tv = tavan(A.reset_index(drop=True), y)
        by = olc(A, y, "D_yerel", "ana")[0]
        bz = olc(A, y, "kot", "ana")[0]
        bp = olc(s[s.kume == "ana"], y, "D2", "ana_plato_dahil")[0]
        satir.append(dict(kume="ana_tavan", olcu=y, koord="D2", n=len(A), beceri=round(tv, 3)))
        artı = sum(v > 0 for v in pb.values())
        huk[y] = (lo > 0, artı >= 2 / 3 * len(pb), b - bk > 0 and fl > 0)
        oz += [f"  {ad}{'' if y in ana else ' (K1 gecmedi)'}",
               f"    ANA {b:+.2f} [{lo:+.2f}, {hi:+.2f}] r {r:+.2f} | lav / eski kaya {bk:+.2f} [{lk:+.2f}, {hk:+.2f}] | fark {b - bk:+.2f} [{fl:+.2f}, {fh:+.2f}]",
               f"    pafta: " + ", ".join(f"{p} {v:+.2f} (n {int((A.pafta == p).sum())})" for p, v in pb.items()) + f"  -> {artı}/{len(pb)} > 0",
               f"    kendi icinde tavan (CV R2) {tv:+.2f} | yerel rolyef ile {by:+.2f} | mutlak kot ile {bz:+.2f} | plato dahil {bp:+.2f}"]
    # yontem denetimi: GLO-30 ile Asama 3 bolge disarida (yalniz asinmis degil, Asama 3 gibi butun D)
    oz += ["", "YONTEM DENETIMI: Asama 3 bolge disarida sinamasinin GLO-30 ile yinelenmesi (butun D2, taban egitim ortalamasi)"]
    a3t = t[a3an & gv].reset_index(drop=True)
    for y, ad in OLCU.items():
        c = []
        for b in ("Damsa_guney", "Karlik", "Bati"):
            e, x = a3t[a3t.bolge_iha != b], a3t[a3t.bolge_iha == b].reset_index(drop=True)
            q = beceri(x, y, tahmin(e, x, y, "D2"), e[y].mean())
            c.append(f"{b} {1 - q.m.sum() / q.o.sum():+.2f}")
        oz.append(f"  {ad:16s} " + " | ".join(c))
    pd.DataFrame(satir).to_csv(os.path.join(A7, "sinama.csv"), index=False)
    i2 = [huk[y] for y in ("egim_med", "rolyef_l") if y in ana]
    if len(i2) == 2 and all(h[0] and h[1] for h in i2):
        H = "TASINIYOR"
    elif any(h[0] and h[1] for h in i2) or (len(i2) == 2 and all(h[0] for h in i2)):
        H = "KISMEN"
    else:
        H = "TASINMIYOR"
    oz += ["", f"HUKUM: {H}", f"HIPOTEZ KARSITLIGI (kapakli ignimbirit > lav / eski kaya): {'DESTEKLENDI' if i2 and all(h[2] for h in i2) else 'DESTEKLENMEDI'}"]
    open(os.path.join(A7, "ozet.txt"), "w", encoding="utf-8").write("\n".join(oz) + "\n")
    print("\n".join(oz))


if __name__ == "__main__":
    main()
