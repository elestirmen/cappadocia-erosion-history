r"""Asama 10h: hacmin bagimsiz (uzakta) denetimi ve vadi altinda ortak hata (protokol esli\PROTOKOL.txt 5, H1-H2; sonuc gorulmeden yazildi).
Kullanim: python -X utf8 a10h_hacim_ek.py -> esli\hacim_ek.txt"""
import os

os.environ["YE_G15"] = "1"
import numpy as np
from scipy import ndimage as ndi
from scipy.cluster.vq import kmeans2

from a10c2_hesap import SIN, ilinti, kapsam, kutu, model
from a10c_hacim import CIK, G15, XQ, YQ, u20
from ortak import KOK

oz = []


def yaz(s):
    oz.append(s)
    print(s, flush=True)


def main():
    v = np.load(os.path.join(CIK, "diskler.npz"))["v"]
    v = v[v[:, 1] <= 2]
    no = np.unique(v[:, 0])
    mr = np.array([[XQ[0, int(v[v[:, 0] == k, 4].mean().round())], YQ[int(v[v[:, 0] == k, 3].mean().round()), 0]] for k in no])
    _, bg = kmeans2((mr - mr.mean(0)) / 1000, 5, seed=1, minit="++")
    hep, rg = [], np.random.default_rng(11)
    for b in range(5):
        t = no[bg == b]
        uz = np.min(np.hypot(*(mr[:, None] - mr[None, bg == b]).transpose(2, 0, 1)), 1)
        e = no[(uz >= 4000)]
        a = v[np.isin(v[:, 0], e)]
        x, bi, si, nd, _ = model(a)
        _, s0, L = ilinti(a, x, bi, si, np.random.default_rng(11))
        u = kapsam(v[np.isin(v[:, 0], t)], x, bi, si, s0, L, 1.0, rg)
        hep.append(u)
        yaz(f"H1 bolge {b}: denenen {len(t)} disk, ogrenilen {len(e)} disk (>= 4 km uzak); yayilim {si[0]:.1f} - {si[-1]:.1f} m; %90 araliga dusen {(u <= 1.645).mean():.2f}")
    u = np.concatenate(hep)
    o = (u <= 1.645).mean()
    k = np.percentile(u, 90) / 1.645
    yaz(f"H1 HAVUZ: {o:.2f} ({len(u)} disk) -> " + ("BAGIMSIZ DENETIMDE DE KALIBRE" if .8 <= o <= .97 else f"KALIBRE DEGIL; 0,90'i veren carpan {k:.2f}"))
    ku = kutu(v[:, 7])
    yaz("   destek (400 disk): " + "; ".join(f"{SIN[i]:.0f}-{SIN[i + 1]:.0f} m: {len(np.unique(v[ku == i, 0]))} disk, {(ku == i).sum()} hucre, RMS {np.sqrt((v[ku == i, 5] ** 2).mean()):.1f} m" for i in range(len(SIN) - 1)))
    for a, b in ((2000, 2500), (2500, 3000), (3000, 3800)):
        s = (v[:, 7] >= a) & (v[:, 7] < b)
        yaz(f"   {a}-{b} m: {len(np.unique(v[s, 0]))} disk, {s.sum()} hucre, ortanca {np.median(v[s, 5]):+.1f}, RMS {np.sqrt((v[s, 5] ** 2).mean()):.1f} m")
    # hacim
    H = dict(np.load(os.path.join(CIK, "hazir.npz")))
    d = np.load(os.path.join(G15, "girdi20.npz"))
    Z, kz = np.load(os.path.join(G15, "kare", "z_00.npy")).astype(float), np.load(os.path.join(G15, "kuzey.npy"))
    m = d["guven"] & d["talep"]
    f0, kn = (u20(H["U"]) - Z)[m], kz[m]
    uz = np.kron(ndi.distance_transform_edt(H["w15"] < .5) * 100, np.ones((5, 5)))[m]
    hac = lambda f: [float(np.maximum(f, 0)[w].sum() * 4e-7) for w in (np.ones(len(kn), bool), kn, ~kn)]
    yaz(f"H2 merkez {hac(f0)[0]:.1f} km3; eksi fark (bugun > kurulan yuzey) olan alan {100 * (f0 < 0).mean():.0f}%, sifir sayilmasa hacim {f0.sum() * 4e-7:.1f} km3")
    for h in (5, 10, 20):
        r = hac(f0 - h * np.clip((uz - 500) / 1000, 0, 1))
        yaz(f"H2 vadi altinda eski yuzey {h} m daha alcak: butun {r[0]:.1f}, kuzey {r[1]:.1f}, guney {r[2]:.1f} km3")
    for a, b in ((0, 100), (100, 500), (500, 1000), (1000, 2000), (2000, 3100)):
        w = (uz >= a) & (uz < b) if a else uz < b
        yaz(f"   platoya uzaklik {a}-{b} m: alan {100 * w.mean():.0f}%, hacim {100 * np.maximum(f0, 0)[w].sum() / np.maximum(f0, 0).sum():.0f}%")
    if not .8 <= o <= .97:
        yaz("   (carpanla hacim araligi ayrica hesaplanmali)")
    open(os.path.join(KOK, "asama10", "esli", "hacim_ek.txt"), "w", encoding="utf-8").write("\n".join(oz) + "\n")


if __name__ == "__main__":
    main()
