r"""Asama 10a: model kumesinin uye tablosu (protokol asama10\OKUBENI.txt 2). Kosu YAPMAZ; tablo kosulardan once donar.
72 uye = 3 kazilma tarihi x 2 kapali ova kurali x 12; alti surekli parametre Latin hiperkup (72 dilim), 20 000 aday tasarimdan hucre ici ve
genel en kucuk uzakligi en buyuk, en buyuk |r| <= 0,10 olan. Cikti asama10\uyeler.csv (varsa uzerine YAZMAZ)."""
import csv
import os
import sys

import numpy as np

from ortak import KOK

A10 = os.path.join(KOK, "asama10")
N, TARIH, OVA = 72, ("G", "O", "E"), ("sabit", "coken")
# ad, alt, ust, olcek
PAR = (("K_tuf", 1e-6, 8e-6, "log"),            # tufun derede kazilabilirligi (a8b birimi); alt birim 0,4 kati
       ("oran_kapak", 0.1, 1.0, "log"),         # kapak K / tuf K (Kizilkaya ve Gordeles ayni)
       ("esik_kapak", 0.0, 200.0, "dogrusal"),  # kapakta dere esigi, m / milyon yil
       ("E_tuf", 50.0, 380.0, "log"),           # acik tuf yuzeyinin alcalmasi, m / milyon yil
       ("yamac_esik", 10.0, 28.6, "dogrusal"),  # yumusak yamacin altina inmedigi egim, derece
       ("yayinim_kat", 0.3, 5.0, "log"))        # butun yayinim katsayilarina carpan


def tasarim(rg):
    return (np.argsort(rg.random((N, len(PAR))), axis=0) + rg.random((N, len(PAR)))) / N


def main():
    yol = os.path.join(A10, "uyeler.csv")
    if os.path.exists(yol):
        sys.exit("uyeler.csv var; tablo donmus, uzerine yazilmaz")
    rg = np.random.default_rng(20261226)
    h = np.repeat(np.arange(6), N // 6)
    ayni = (h[:, None] == h[None]) & ~np.eye(N, dtype=bool)
    en, X = -1.0, None
    for _ in range(20000):
        x = tasarim(rg)
        r = np.abs(np.corrcoef(x.T) - np.eye(len(PAR))).max()
        if r > .10:
            continue
        u = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        s = min(u[ayni].min(), 1.5 * u[~np.eye(N, dtype=bool)].min())
        if s > en:
            en, X = s, x
    sat = []
    for i in range(N):
        s = dict(uye=f"U{i + 1:02d}", tarih=TARIH[h[i] // 2], ova=OVA[h[i] % 2])
        for (ad, a, b, o), v in zip(PAR, X[i]):
            s[ad] = float(f"{(a * (b / a) ** v if o == 'log' else a + (b - a) * v):.4g}")
        sat.append(s)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sat[0]))
        w.writeheader()
        w.writerows(sat)
    print("yazildi", yol, "| en kucuk uzaklik", round(en, 3), "| en buyuk |r|", np.abs(np.corrcoef(X.T) - np.eye(len(PAR))).max().round(3))


if __name__ == "__main__":
    main()
