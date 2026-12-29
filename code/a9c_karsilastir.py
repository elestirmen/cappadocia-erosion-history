r"""Asama 9c: model bugunu - gercek bugun (protokol asama9\OKUBENI.txt 0). Cikti asama9\: olcu.csv, hukum.txt, karsilastirma.png, dagilim.png"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from a8c_kayac import C, DX, R, X0, Y0
from ortak import KOK

A8, A9 = os.path.join(KOK, "asama8"), os.path.join(KOK, "asama9")
G15 = os.path.join(KOK, "asama9", "g15")                          # GEM-15 + IHA yuzeyli takim: ortam degiskeni YE_G15=1
if os.environ.get("YE_G15"):
    A8 = A9 = G15
ALT = (("Damsa", 669500, 4262500, 5000), ("Karlik", 672500, 4270000, 4000), ("Soganli", 673000, 4246000, 5000), ("guney plato", 660000, 4256000, 5000))


def egim(z):
    gy, gx = np.gradient(z, DX)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def rolyef(z):
    return ndi.maximum_filter(z, 51) - ndi.minimum_filter(z, 51)


def ks(a, b):
    q = np.linspace(-50, 700, 751)
    Fa, Fb = np.searchsorted(np.sort(a), q, "right") / len(a), np.searchsorted(np.sort(b), q, "right") / len(b)
    return float(np.abs(Fa - Fb).max())


def olcu(z, S0, T2, m):
    D = (S0 - z)[m]
    e, r = egim(z)[m], rolyef(z)[m]
    a = D >= 20
    return dict(alcalma=D.mean(), kornis=(z >= T2)[m].mean(), egim=np.median(e[a]) if a.sum() > 50 else np.nan, rolyef=np.median(r), asinmis=a.mean(), derin=(D >= 100).mean(), D=D)


def kiyas(o, g):
    return dict(B1=o["alcalma"] / g["alcalma"], B2=o["kornis"] - g["kornis"], B3=ks(o["D"], g["D"]), B4=o["egim"] / g["egim"], B5=o["rolyef"] / g["rolyef"])


def gecer(b):
    ic = lambda x: np.isfinite(x) and .7 <= x <= 1.3
    return [ic(b["B1"]), abs(b["B2"]) <= .10, b["B3"] <= .15, ic(b["B4"]), ic(b["B5"])]


def sapma(b):
    L = math.log(1.3)
    f = lambda x: abs(math.log(max(x, 1e-3))) / L if np.isfinite(x) else 10.
    return float(np.mean([f(b["B1"]), abs(b["B2"]) / .10, b["B3"] / .15, f(b["B4"]), f(b["B5"])]))


def main(kosular=None, ek=""):
    d, g = np.load(os.path.join(A8, "girdi20.npz")), np.load(os.path.join(A9, "girdi9.npz"))
    zg = np.load(os.path.join(A8, "kare", "z_00.npy")).astype(float)
    S0, T2 = g["S0"].astype(float), g["T2"].astype(float)
    m = d["guven"] & d["talep"]
    XX, YY = np.meshgrid(X0 + (np.arange(C) + .5) * DX, Y0 - (np.arange(R) + .5) * DX)
    G = olcu(zg, S0, T2, m)
    bl = (np.arange(R) // 100)[:, None] * 1000 + (np.arange(C) // 100)[None]
    ub, ti = np.unique(bl[m], return_inverse=True)
    say = np.bincount(ti)
    tut = say >= 5000
    bo = lambda v: (np.bincount(ti, v[m].astype(float)) / say)[tut]
    Dg = S0 - zg
    bg = bo(Dg)
    nehir = g["A"] > 8e9
    yak = ndi.distance_transform_edt(~(nehir | g["graben"])) * DX
    by = bo(-yak)
    rg = np.random.default_rng(1)

    def boot(f, n=2000):
        N = len(bg)
        v = [f(rg.integers(0, N, N)) for _ in range(n)]
        return np.nanpercentile(v, (2.5, 97.5))
    sat, met = [], [f"GERCEK BUGUN (guven ve harita, {m.sum() * 4e-4:.0f} km2): alcalma {G['alcalma']:.1f} m, kornis payi {G['kornis']:.3f}, asinmis yerin ortanca egimi {G['egim']:.1f} derece,"
                    f" 1 km rolyef ortancasi {G['rolyef']:.0f} m, D >= 20 payi {G['asinmis']:.2f}, D >= 100 payi {G['derin']:.2f}",
                    f"Y1 taban cizgisi (nehre / ovaya yakinlik) Spearman {spearmanr(by, bg)[0]:.2f}; {len(bg)} kare"]
    ol = ndi.distance_transform_edt(~(g["A"] >= 1e6)) * DX
    plg = (Dg < 20)
    sr = np.sort(ol[m])[::-1]
    esik = sr[int(plg[m].sum()) - 1]
    tb = ol >= esik
    iou = lambda a, b: (a & b)[m].sum() / (a | b)[m].sum()
    met.append(f"Y2 taban cizgisi (drenaji >= 1 km2 olan bugunku dereye en uzak, ayni alan; esik {esik:.0f} m) IoU {iou(tb, plg):.3f}")
    Z = {}
    for q in kosular or [a + b for a in "GOE" for b in "RV"]:
        yol = os.path.join(A9, f"kosu_{q}", "z_00.npy")
        if not os.path.exists(yol):
            print("yok", q)
            continue
        z = np.load(yol).astype(float)
        Z[q] = z
        o = olcu(z, S0, T2, m)
        b = kiyas(o, G)
        gc = gecer(b)
        bm = bo(S0 - z)
        y1 = spearmanr(bm, bg)[0]
        ga = boot(lambda i: spearmanr(bm[i], bg[i])[0], 1000)
        s = dict(kosu=q, alcalma=round(o["alcalma"], 1), kornis=round(o["kornis"], 3), egim=round(o["egim"], 1), rolyef=round(o["rolyef"], 1), asinmis=round(o["asinmis"], 3), derin=round(o["derin"], 3),
                 **{k: round(v, 3) for k, v in b.items()}, gecen=sum(gc), sapma=round(sapma(b), 2), Y1=round(y1, 2), Y1_alt=round(ga[0], 2), Y1_ust=round(ga[1], 2))
        if q[1] == "V" and len(q) == 2:
            pm = (S0 - z) < 20
            i1, i2, u1, u2 = (np.bincount(ti, x[m].astype(float)) for x in (pm & plg, tb & plg, pm | plg, tb | plg))
            f = lambda i: i1[i].sum() / u1[i].sum() - i2[i].sum() / u2[i].sum()
            N = len(i1)
            v = [f(rg.integers(0, N, N)) for _ in range(2000)]
            s.update(Y2=round(iou(pm, plg), 3), Y2_fark=round(f(np.arange(N)), 3), Y2_alt=round(np.percentile(v, 2.5), 3), Y2_ust=round(np.percentile(v, 97.5), 3))
        for ad, e, n, r in ALT:
            w = m & (np.abs(XX - e) < r) & (np.abs(YY - n) < r)
            a, c = olcu(z, S0, T2, w), olcu(zg, S0, T2, w)
            s[f"{ad}_alcalma"] = f"{a['alcalma']:.0f}/{c['alcalma']:.0f}"
            s[f"{ad}_kornis"] = f"{a['kornis']:.2f}/{c['kornis']:.2f}"
        sat.append(s)
        met.append(f"{q}: " + " ".join(f"{k}={v:.2f}{'+' if t else '-'}" for (k, v), t in zip(b.items(), gc)) + f" | gecen {sum(gc)}/5, sapma {s['sapma']} | Y1 {y1:.2f} [{ga[0]:.2f}, {ga[1]:.2f}]"
                   + (f" | Y2 {s['Y2']} (taban farki {s['Y2_fark']:+} [{s['Y2_alt']}, {s['Y2_ust']}])" if "Y2" in s else ""))
    if not kosular:
        for T in "GOE":
            x = {s["kosu"]: s["gecen"] for s in sat if s["kosu"][0] == T}
            if len(x) == 2:
                met.append(f"HUKUM {T}: " + ("TUTUYOR" if min(x.values()) == 5 else "KISMEN" if min(x.values()) >= 3 else "TUTMUYOR"))
    al = sorted({k for s in sat for k in s}, key=lambda k: [k2 for s in sat for k2 in s].index(k))
    with open(os.path.join(A9, f"olcu{ek}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=al)
        w.writeheader()
        w.writerows(sat)
    open(os.path.join(A9, f"hukum{ek}.txt"), "w", encoding="utf-8").write("\n".join(met) + "\n")
    print("\n".join(met))
    ls = LightSource(315, 40)
    k = np.s_[300:3000:2, 250:2100:2]
    n = len(Z) + 1
    fig, ax = plt.subplots(1, n, figsize=(6 * n, 9), constrained_layout=True)
    for a, (ad, z) in zip(np.ravel(ax), [("gerçek bugün", zg), *Z.items()]):
        a.imshow(ls.shade(np.clip((S0 - z)[k], 0, 400), cmap=plt.cm.YlOrBr, vmin=0, vmax=400, blend_mode="soft"), alpha=0)
        a.imshow(ls.hillshade(z[k], vert_exag=2, dx=40, dy=40), cmap="gray")
        a.imshow(np.where(m, S0 - z, np.nan)[k], cmap="YlOrBr", vmin=0, vmax=400, alpha=.45)
        a.set_title(ad), a.axis("off")
    fig.savefig(os.path.join(A9, f"karsilastirma{ek}.png"), dpi=55)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    q = np.arange(0, 400, 2)
    for ad, z in [("gerçek", zg), *Z.items()]:
        v = np.sort((S0 - z)[m])
        ax[0].plot(q, 1 - np.searchsorted(v, q) / len(v), "k-" if ad == "gerçek" else "-", lw=3 if ad == "gerçek" else 1.5, label=ad)
        e, D = egim(z)[m], (S0 - z)[m]
        bb = np.arange(0, 340, 20)
        ax[1].plot(bb + 10, [np.median(e[(D >= x) & (D < x + 20)]) if ((D >= x) & (D < x + 20)).sum() > 200 else np.nan for x in bb], "k-" if ad == "gerçek" else "-", lw=3 if ad == "gerçek" else 1.5)
    ax[0].set(xlabel="eski yüzeyden alçalma (m)", ylabel="bundan fazla alçalan alan payı"), ax[0].legend()
    ax[1].set(xlabel="eski yüzeyden alçalma (m)", ylabel="ortanca eğim (derece)")
    fig.savefig(os.path.join(A9, f"dagilim{ek}.png"), dpi=80)


def havza():
    """bugunku drenajla Kizilirmak'a akan hucreler (KUZEY); gerisi kapali ovalara (GUNEY)"""
    yol = os.path.join(A9, "kuzey.npy")
    if not os.path.exists(yol):
        import a8b_model as m8
        d = np.load(os.path.join(A8, "girdi20.npz"))
        z = np.load(os.path.join(A8, "kare", "z_00.npy")).astype(float)
        md = m8.Model(z, d["durum"], DX, d["T1"], d["T2"], d["T3"], d["SERT"], taban=0., A0=d["A0"], cukurlu=True)
        md.akis()
        k = np.zeros(z.size, bool)
        kok = (md.st == 2) & (d["taban"].ravel() > 0)
        for i in md.sira:
            k[i] = kok[i] if md.rec[i] == i else k[md.rec[i]]
        np.save(yol, k.reshape(z.shape))
    return np.load(yol)


def ikiyari(kosular):
    """kesif: ayar bir yarida, okuma oteki yarida"""
    d, g = np.load(os.path.join(A8, "girdi20.npz")), np.load(os.path.join(A9, "girdi9.npz"))
    zg = np.load(os.path.join(A8, "kare", "z_00.npy")).astype(float)
    S0, T2 = g["S0"].astype(float), g["T2"].astype(float)
    m, kz = d["guven"] & d["talep"], havza()
    Y = {"KUZEY": m & kz, "GUNEY": m & ~kz}
    G = {a: olcu(zg, S0, T2, w) for a, w in Y.items()}
    met = [f"{a}: {w.sum() * 4e-4:.0f} km2, gercek alcalma {G[a]['alcalma']:.1f} m, kornis {G[a]['kornis']:.3f}, egim {G[a]['egim']:.1f}, rolyef {G[a]['rolyef']:.0f}, D>=20 {G[a]['asinmis']:.2f}" for a, w in Y.items()]
    T = {}
    for q in kosular:
        z = np.load(os.path.join(A9, f"kosu_{q}", "z_00.npy")).astype(float)
        for a, w in Y.items():
            b = kiyas(olcu(z, S0, T2, w), G[a])
            T[q, a] = (sapma(b), gecer(b))
            met.append(f"  {q:6s} {a}: " + " ".join(f"{k}={v:.2f}{'+' if t else '-'}" for (k, v), t in zip(b.items(), gecer(b))) + f" | gecen {sum(gecer(b))}/5 sapma {sapma(b):.2f}")
    for a, o in (("KUZEY", "GUNEY"), ("GUNEY", "KUZEY")):
        q = min(kosular, key=lambda k: T[k, a][0])
        met.append(f"AYAR {a} -> {q}; SINAMA {o}: {sum(T[q, o][1])}/5, sapma {T[q, o][0]:.2f}")
    print("\n".join(met))
    open(os.path.join(A9, "kesif_ikiyari.txt"), "w", encoding="utf-8").write("\n".join(met) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["ikiyari"]:
        ikiyari(sys.argv[2:])
        sys.exit()
    main(sys.argv[2:] or None, sys.argv[1] if len(sys.argv) > 1 else "")
