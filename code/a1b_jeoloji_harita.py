r"""Asama 1b: Sayin (2008) Sekil 3.1 jeoloji haritasini konumlandirip birim rasterine cevirir.

Kaynak: Sayin, M. N. (2008) ODTU doktora tezi, Sekil 3.1 "Geological map of the Urgup (Nevsehir) area"
(PDF s. 36, gomulu JPEG 547 x 809, ~41.5 m / piksel). Harita cografi kuzey yukari, kenarlarinda UTM 36
isaretleri var. Konumlandirma: kenar isaretleri (yalniz E ya da yalniz N verir) + iki kasaba dairesi
(Urgup, Mustafapasa; OSM noktalari). E ve N ayri en kucuk kareler afin (3'er katsayi).

Cikti (asama1\jeoloji\):
  sayin2008_kaynak.jpeg          PDF'ten cikarilan goruntu
  sayin2008_birim_10m.tif        10 m birim kodu (izgara = asama1 izgara.json), 0 = harita disi
  sayin2008_birim_lejant.csv     kod, birim, lejant rengi
  sayin2008_konum_artik.csv      kontrol noktasi artiklari
  sayin2008_kontrol.png          kabartma uzerine birim sinirlari

Kullanim: python a1b_jeoloji_harita.py (once a1a_yuzey.py)
"""
import csv
import json
import os

import fitz
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ortak import KOK

KAYNAK_PDF = os.path.join(KOK, "asama0", "kaynaklar", "Sayin_2008_ODTU_doktora_tezi.pdf")
CIK = os.path.join(KOK, "asama1", "jeoloji")

# Lejant: (kod, ad, lejant ornek kutusunun piksel merkezi (x, y) gomulu JPEG'de)
LEJANT = [
    (1, "Alluvyon", (154, 656)),
    (2, "Kuvaterner cokelleri", (154, 666)),
    (3, "Kizilkaya", (154, 676)),
    (4, "Topuzdag lavi", (154, 685)),
    (5, "Gordeles", (154, 695)),
    (6, "Tahar", (154, 704)),
    (7, "Cemilkoy", (154, 714)),
    (8, "Damsa lavi", (154, 723)),
    (9, "Sarimadentepe", (154, 733)),
    (10, "Zelve", (154, 742)),
    (11, "Kavak", (154, 752)),
    (12, "Yesilhisar formasyonu", (154, 762)),
    (13, "Plutonik", (154, 771)),
    (14, "Ofiyolit", (154, 781)),
    (15, "Cokek uyesi", (137, 700)),
]

# Kontrol noktalari (gomulu JPEG pikseli). Isaret etiketlerinin merkezi grid cizgisinin uzerinde kabul edildi.
E_NOKTA = [  # (px, py, E)
    (68, 641, 655000), (191, 641, 660000), (309, 641, 665000),   # alt kenar
    (200, 57, 660000), (319, 57, 665000),                       # ust kenar
    (433, 310, 670000), (431, 525, 670000),                     # dogu girintisi
]
N_NOKTA = [  # (px, py, N)
    (384, 361, 4275000),   # dogu girintisinin dikey kenari, "75"
    (145, 57, 4287000),    # sol ust kose, "4287000"
]
# Afin sonrasi ek kaydirma (m): kaydirma sinamasi (dx, dy = -150 ... +150 m, 30 m adim) Kizilkaya - Cemilkoy
# yerel kot farkini ve alluvyonun duzlugunu en iyi dogu +30, kuzey +30 m'de verdi (fark kucuk, < 1 piksel).
KAYDIRMA_E = 30.0
KAYDIRMA_N = 30.0
CERCEVE = [(145, 57), (402, 60), (486, 310), (385, 310), (382, 525), (452, 526), (528, 738), (531, 787),
           (376, 787), (378, 642), (10, 642), (10, 487), (48, 487), (51, 305)]
KOY = [  # (px, py, E, N): harita dairesi -> OSM noktasi
    (344, 294.5, 666394, 4277457),   # Urgup
    (317, 415.5, 665223, 4272253),   # Mustafapasa
]


def goruntu():
    d = fitz.open(KAYNAK_PDF)
    p = d[35]
    x = p.get_images(full=True)[0][0]
    b = d.extract_image(x)
    yol = os.path.join(CIK, "sayin2008_kaynak.jpeg")
    with open(yol, "wb") as f:
        f.write(b["image"])
    return np.asarray(Image.open(yol).convert("RGB")).astype(np.float32)


def afin():
    # E = a px + b py + c ; N = d px + e py + f
    AE, bE, AN, bN = [], [], [], []
    for px, py, e in E_NOKTA:
        AE.append([px, py, 1]); bE.append(e)
    for px, py, n in N_NOKTA:
        AN.append([px, py, 1]); bN.append(n)
    for px, py, e, n in KOY:
        AE.append([px, py, 1]); bE.append(e)
        AN.append([px, py, 1]); bN.append(n)
    AE, bE, AN, bN = map(np.asarray, (AE, bE, AN, bN))
    cE = np.linalg.lstsq(AE, bE, rcond=None)[0]
    cN = np.linalg.lstsq(AN, bN, rcond=None)[0]
    satir = []
    for px, py, e in E_NOKTA:
        satir.append(("isaret_E", px, py, e, "", cE @ [px, py, 1] - e, ""))
    for px, py, n in N_NOKTA:
        satir.append(("isaret_N", px, py, "", n, "", cN @ [px, py, 1] - n))
    for px, py, e, n in KOY:
        satir.append(("koy", px, py, e, n, cE @ [px, py, 1] - e, cN @ [px, py, 1] - n))
    return cE, cN, satir


def siniflandir(img):
    renk = []
    for kod, ad, (x, y) in LEJANT:
        r = np.median(img[y - 1:y + 2, x - 3:x + 4].reshape(-1, 3), axis=0)
        renk.append(r)
    renk = np.array(renk)
    H, W, _ = img.shape
    d = ((img.reshape(-1, 1, 3) - renk[None]) ** 2).sum(-1)
    k = d.argmin(1)
    en = np.sqrt(d.min(1))
    kod = np.array([l[0] for l in LEJANT])[k].reshape(H, W)
    kod[en.reshape(H, W) > 60] = 0   # cizgi, yazi, gecis pikseli
    # yazi / sinir cizgisi bosluklarini cogunluk komsuyla doldur
    for _ in range(3):
        bos = kod == 0
        if not bos.any():
            break
        idx = ndi.distance_transform_edt(bos, return_distances=False, return_indices=True)
        dol = kod[tuple(idx)]
        yakin = ndi.distance_transform_edt(bos) <= 3
        kod = np.where(bos & yakin, dol, kod)
    # tek pikselli gurultu: 3x3 cogunluk
    def mod(v):
        v = v.astype(int)
        return np.bincount(v, minlength=16).argmax()
    kod = ndi.generic_filter(kod, mod, size=3).astype(np.uint8)
    return kod, renk


def main():
    os.makedirs(CIK, exist_ok=True)
    img = goruntu()
    cE, cN, satir = afin()
    with open(os.path.join(CIK, "sayin2008_konum_artik.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tur", "px", "py", "E", "N", "artik_E_m", "artik_N_m"])
        for s in satir:
            w.writerow([s[0], s[1], s[2], s[3], s[4],
                        "" if s[5] == "" else round(float(s[5]), 1),
                        "" if s[6] == "" else round(float(s[6]), 1)])
    print("E katsayilari", cE, "N katsayilari", cN)
    for s in satir:
        print(s[0], s[1], s[2], "dE", s[5], "dN", s[6])
    kod, renk = siniflandir(img)
    # harita cercevesi (beyaz alluvyon ile beyaz kagit ayrilsin diye elle izlendi; kose pikselleri)
    from PIL import ImageDraw
    m = Image.new("L", (img.shape[1], img.shape[0]), 0)
    ImageDraw.Draw(m).polygon(CERCEVE, fill=1)
    harita = np.asarray(m).astype(bool)
    harita = ndi.binary_erosion(harita, iterations=2)  # cerceve cizgisinin kendisi
    kod[~harita] = 0
    with open(os.path.join(CIK, "sayin2008_birim_lejant.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kod", "birim", "R", "G", "B"])
        for (k, ad, _), r in zip(LEJANT, renk):
            w.writerow([k, ad, *[int(round(v)) for v in r]])
    # 10 m izgaraya: hedef hucre merkezi -> UTM -> piksel (ters afin)
    g = json.load(open(os.path.join(KOK, "asama1", "izgara.json")))
    Y = np.load(os.path.join(KOK, "asama1", "yuzey10.npz"))["Z"]
    R, C = Y.shape
    xs = g["x0"] + (np.arange(C) + 0.5) * g["k10"]
    ys = g["y0"] - (np.arange(R) + 0.5) * g["k10"]
    XX, YY = np.meshgrid(xs, ys)
    M = np.array([[cE[0], cE[1]], [cN[0], cN[1]]])
    Mi = np.linalg.inv(M)
    dx = XX - KAYDIRMA_E - cE[2]
    dy = YY - KAYDIRMA_N - cN[2]
    px = Mi[0, 0] * dx + Mi[0, 1] * dy
    py = Mi[1, 0] * dx + Mi[1, 1] * dy
    pi = np.round(px).astype(int)
    pj = np.round(py).astype(int)
    ic = (pi >= 0) & (pi < kod.shape[1]) & (pj >= 0) & (pj < kod.shape[0])
    B = np.zeros((R, C), np.uint8)
    B[ic] = kod[pj[ic], pi[ic]]
    np.save(os.path.join(CIK, "sayin2008_birim_10m.npy"), B)
    try:
        import rasterio
        from rasterio.transform import from_origin
        with rasterio.open(os.path.join(CIK, "sayin2008_birim_10m.tif"), "w", driver="GTiff", height=R, width=C,
                           count=1, dtype="uint8", crs="EPSG:32636",
                           transform=from_origin(g["x0"], g["y0"], g["k10"], g["k10"]), nodata=0,
                           compress="deflate") as d:
            d.write(B, 1)
    except ImportError:
        pass
    # ozet: birim payi ve kot (ortometrik)
    gec = np.isfinite(Y)
    print("izgaranin haritada kalan payi", round(float(((B > 0) & gec).sum() / gec.sum()), 3))
    for k, ad, _ in LEJANT:
        m = (B == k) & gec
        if m.sum() < 50:
            continue
        z = Y[m]
        print(f"{k:2d} {ad:22s} {m.sum() * 1e-4:7.2f} km2  kot p10/p50/p90 {np.percentile(z, 10):6.0f} "
              f"{np.percentile(z, 50):6.0f} {np.percentile(z, 90):6.0f}")


if __name__ == "__main__":
    main()
