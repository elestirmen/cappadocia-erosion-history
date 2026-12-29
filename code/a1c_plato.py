r"""Asama 1c: Kizilkaya kapak yuzeyi noktalari (zarfin dayanagi) ve kaynak haritasi 10 m paylari.

Kapak noktasi (K):
  (a) jeoloji haritasinda (Sayin 2008, a1b) Kizilkaya ve egim < ESIK_EGIM;
  (b) harita disinda: egim < ESIK_EGIM, (a)'ya uydurulan saglam ikinci derece egilim yuzeyine |fark| < BANT m,
      2 km pencerede yerel yuksek (konum >= KONUM), parca >= 2 ha.
  Harita icinde Kizilkaya olmayan duz yerler K sayilmaz (Kuvaterner ortu dahil; sonra bakilabilir).
  Tutarlilik: (a) da egilimden en cok 40 m sapabilir; hepsi 500 m icindeki en yuksek kapak noktasindan en cok
  40 m asagida olabilir (dar Kizilkaya seritleri 1-3 piksel kaymayla vadi icine dusuyordu).
Kaynak haritasi (kaya-dusmesi kaynak_a1_m5_05m.tif bant 1: 1 yar, 2 kule, 3 sirt) 10 m paylari -> kaynak10.npz.

Cikti asama1\plato\: kapak_nokta.npy (0 yok, 1 harita Kizilkaya, 2 harita disi egilim), egilim.json, kapak_ozet.txt
"""
import json
import os

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi

from ortak import KOK, KAYA_VERI

A1 = os.path.join(KOK, "asama1")
CIK = os.path.join(A1, "plato")
ESIK_EGIM = 8.0   # derece
BANT = 30.0       # m
KONUM = 0.75      # 2 km pencerede (Z - min) / (max - min)
BANT_HARITA = 40.0  # m, harita Kizilkaya hucreleri icin egilimden en buyuk sapma
YEREL_FARK = 40.0   # m, 500 m icindeki en yuksek kapak noktasindan en buyuk dusus


def kaynak10(g):
    yol = os.path.join(A1, "kaynak10.npz")
    if os.path.exists(yol):
        return dict(np.load(yol))
    R, C, P = g["R"], g["C"], g["pay_hucre"]
    out = {k: np.zeros((R, C), np.float32) for k in ("yar", "kule", "sirt", "kapsam")}
    with rasterio.open(os.path.join(KAYA_VERI, "kaynak_a1_m5_05m.tif")) as s:
        assert abs(s.transform.c - (g["x0"] + P * 10)) < 0.01 and abs(s.transform.f - (g["y0"] - P * 10)) < 0.01
        r10, c10 = s.height // 20, s.width // 20
        nd = s.nodata
        for i0 in range(0, r10, 50):
            n = min(50, r10 - i0)
            a = s.read(1, window=Window(0, i0 * 20, c10 * 20, n * 20))
            b = a.reshape(n, 20, c10, 20)
            sl = (slice(P + i0, P + i0 + n), slice(P, P + c10))
            out["yar"][sl] = (b == 1).mean(axis=(1, 3))
            out["kule"][sl] = (b == 2).mean(axis=(1, 3))
            out["sirt"][sl] = (b == 3).mean(axis=(1, 3))
            out["kapsam"][sl] = (b != nd).mean(axis=(1, 3)) if nd is not None else 1.0
    np.savez_compressed(yol, **out)
    return out


def egilim_uydur(E, N, Zv):
    e0, n0 = E.mean(), N.mean()
    x, y = (E - e0) / 1000, (N - n0) / 1000
    A = np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]
    w = np.ones_like(Zv)
    for _ in range(10):
        c = np.linalg.lstsq(A * w[:, None], Zv * w, rcond=None)[0]
        r = Zv - A @ c
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        w = np.where(np.abs(r) <= 2 * s, 1.0, 2 * s / np.maximum(np.abs(r), 1e-6))  # Huber
    return dict(e0=float(e0), n0=float(n0), c=[float(v) for v in c], s_mad=float(s),
                r_p05=float(np.percentile(r, 5)), r_p95=float(np.percentile(r, 95)))


def egilim(g, EE, NN):
    x, y = (EE - g["e0"]) / 1000, (NN - g["n0"]) / 1000
    c = g["c"]
    return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y


def main():
    os.makedirs(CIK, exist_ok=True)
    g = json.load(open(os.path.join(A1, "izgara.json")))
    y = np.load(os.path.join(A1, "yuzey10.npz"))
    Z, eg = y["Z"], y["egim"]
    B = np.load(os.path.join(A1, "jeoloji", "sayin2008_birim_10m.npy"))
    kaynak10(g)
    R, C = Z.shape
    xs = g["x0"] + (np.arange(C) + 0.5) * 10
    ys = g["y0"] - (np.arange(R) + 0.5) * 10
    EE, NN = np.meshgrid(xs, ys)
    duz = (eg < ESIK_EGIM) & np.isfinite(Z)
    ka = (B == 3) & duz
    ka = ndi.binary_opening(ka, iterations=1)
    m = ka[::3, ::3]
    t = egilim_uydur(EE[::3, ::3][m], NN[::3, ::3][m], Z[::3, ::3][m])
    T = egilim(t, EE, NN)
    Zf = np.where(np.isfinite(Z), Z, np.nanmin(Z))
    mn = ndi.minimum_filter(Zf, size=201)
    mx = ndi.maximum_filter(Zf, size=201)
    konum = (Zf - mn) / np.maximum(mx - mn, 1)
    kb = duz & (B == 0) & (np.abs(Z - T) < BANT) & (konum >= KONUM)
    kb = ndi.binary_opening(kb, iterations=1)
    lbl, n = ndi.label(kb)
    boy = np.bincount(lbl.ravel())
    kb &= (boy[lbl] >= 200)
    # tutarlilik: haritanin Kizilkaya'si da egilimden en cok BANT_HARITA m sapabilir (dar seritler ~1-3 piksel
    # kaymayla vadi yamacina dusuyor); her kapak noktasi 500 m icindeki en yuksek kapak noktasindan en cok
    # YEREL_FARK m asagida olabilir (Kizilkaya 5-25 m kalin).
    ka0 = int(ka.sum())
    ka &= np.abs(Z - T) < BANT_HARITA
    hep = ka | kb
    zk = np.where(hep, Z, -np.inf)
    yy, xx = np.ogrid[-50:51, -50:51]
    mxk = ndi.maximum_filter(zk, footprint=(xx * xx + yy * yy) <= 2500)
    tut = Z >= mxk - YEREL_FARK
    ka1, kb1 = int(ka.sum()), int(kb.sum())
    ka &= tut
    kb &= tut
    print(f"tutarlilik: harita K {ka0} -> egilim bandi {ka1} -> yerel {int(ka.sum())}; harita disi {kb1} -> "
          f"{int(kb.sum())}")
    K = np.zeros(Z.shape, np.uint8)
    K[ka] = 1
    K[kb] = 2
    np.save(os.path.join(CIK, "kapak_nokta.npy"), K)
    json.dump(t, open(os.path.join(CIK, "egilim.json"), "w"), indent=1)
    sat = [f"egilim (Kizilkaya duz hucreleri, {int(m.sum())} ornek, 30 m): katsayilar {np.round(t['c'], 3).tolist()}",
           f"  saglam artik yayilimi (MAD) {t['s_mad']:.1f} m, artik p5 / p95 {t['r_p05']:.1f} / {t['r_p95']:.1f} m",
           f"K hucre: harita Kizilkaya {int(ka.sum())} ({ka.sum() / 100:.0f} ha), harita disi {int(kb.sum())} "
           f"({kb.sum() / 100:.0f} ha)"]
    for ad, mm in (("harita", ka), ("harita disi", kb)):
        if mm.sum():
            sat.append(f"  {ad}: kot p5/p50/p95 " + " / ".join(f"{v:.0f}" for v in np.percentile(Z[mm], [5, 50, 95])))
    # egilim yonu: bolge merkezinde dusey egim (m/km) ve yonu
    c = t["c"]
    sat.append(f"  egilim merkezde: dZ/dE {c[1]:.1f} m/km, dZ/dN {c[2]:.1f} m/km")
    open(os.path.join(CIK, "kapak_ozet.txt"), "w", encoding="utf-8").write("\n".join(sat) + "\n")
    print("\n".join(sat))


if __name__ == "__main__":
    main()
