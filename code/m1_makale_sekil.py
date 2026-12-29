r"""m1: Geomorphology makalesinin yedi sekli (Ingilizce, 190 mm, 500 dpi). Yeni hesap yok: asama3, 7, 9, 10 ciktilari yalniz okunur.
Kullanim: python m1_makale_sekil.py 1 [2 ... 7] [onizleme]   -> Arastirma\yuzey-evrimi-kapadokya\02_Sekiller\Fig<n>.png
          onizleme: 150 dpi, scratch klasorune (YE_ONIZLE ortam degiskeni)"""
import json
import os
import re
import sys

os.environ["YE_G15"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage as ndi

from ortak import KOK

ARA = os.environ.get("ARASTIRMA", os.path.join(KOK, "..", "output"))
CIK = os.path.join(ARA, "yuzey-evrimi-kapadokya", "02_Sekiller")
G15, A3, A7, A10 = (os.path.join(KOK, *p) for p in (("asama9", "g15"), ("asama3",), ("asama7",), ("asama10",)))
SON = os.path.join(A10, "sonuc")
X0, Y0, DX = 645997.0, 4297190.0, 20.0
MM = 1 / 25.4
INK, INK2, GRID = "#191919", "#5a5a5a", "#e2e2e2"
BOLGE = dict(egitim="#257de0", yeni="#f47230", bati="#6a4ce2")
IHA = "#c2185b"
TARIH = {"E": ("5.2 Ma", "#0e3d7e"), "O": ("3.5 Ma", "#257de0"), "G": ("2.7 Ma", "#84b9f3")}
ASIN = LinearSegmentedColormap.from_list("asin", ["#fdf6e3", "#f7dca6", "#eeb266", "#d9803b", "#a94f22", "#6b2b12"])
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.edgecolor": "#8a8a8a", "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False, "axes.unicode_minus": True,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
HALO = [pe.withStroke(linewidth=1.8, foreground="white")]


def harf(ax, h, x=0, y=1.0, dx=-0.0):
    ax.annotate(h, (x, y), xycoords="axes fraction", xytext=(dx, 3), textcoords="offset points", fontsize=9, fontweight="bold", va="bottom", ha="left")


def yaz(fig, n):
    if "onizleme" in sys.argv:
        yol, dpi = os.path.join(os.environ["YE_ONIZLE"], f"Fig{n}.png"), 170
    else:
        yol, dpi = os.path.join(CIK, f"Fig{n}.png"), 500
    fig.savefig(yol, dpi=dpi, facecolor="white")
    print(yol, [round(v / MM) for v in fig.get_size_inches()], "mm", flush=True)


def girdi():
    d, g = np.load(os.path.join(G15, "girdi20.npz")), np.load(os.path.join(G15, "girdi9.npz"))
    return d, g, np.load(os.path.join(G15, "kuzey.npy")), np.load(os.path.join(G15, "kare", "z_00.npy")).astype(float)


def kabartma(z, dx=DX, ve=2.0):
    """iki yonlu yumusak kabartma, 0-1"""
    gy, gx = np.gradient(z * ve, dx)
    e, a = np.arctan(np.hypot(gx, gy)), np.arctan2(-gx, gy)
    h = 0
    for az, alt, w in ((315, 45, .65), (45, 60, .35)):
        az, alt = np.radians(az), np.radians(alt)
        h = h + w * (np.sin(alt) * np.cos(e) + np.cos(alt) * np.sin(e) * np.cos(az - a))
    return np.clip((h - .25) / .7, 0, 1)


def kapla(renk, hs, guc=.55):
    """rgb (0-1) x kabartma"""
    return np.clip(renk * (1 - guc + guc * (hs[..., None] * 1.15)), 0, 1)


def km(ax, xl, yl, adim=10, etiket=True):
    ax.set(xlim=xl, ylim=yl, aspect="equal")
    ax.set_xticks([v for v in range(600, 720, adim) if xl[0] <= v <= xl[1]]), ax.set_yticks([v for v in range(4200, 4320, adim) if yl[0] <= v <= yl[1]])
    ax.tick_params(labelbottom=etiket, labelleft=etiket)
    if etiket:
        ax.set_xlabel("Easting (km, UTM 36N)"), ax.set_ylabel("Northing (km)")
        ax.set_yticks(ax.get_yticks(), [str(int(v)) for v in ax.get_yticks()], rotation=90, va="center")
    for s in ax.spines.values():
        s.set_visible(True)


def cubuk(ax, x, y, L=5):
    ax.plot([x, x + L], [y, y], "-", color=INK, lw=1.6, solid_capstyle="butt", path_effects=HALO, zorder=9)
    ax.text(x + L / 2, y + .5, f"{L} km", ha="center", va="bottom", fontsize=6.5, path_effects=HALO, zorder=9)


EXT = (X0 / 1e3, (X0 + 2290 * DX) / 1e3, (Y0 - 3400 * DX) / 1e3, Y0 / 1e3)
XX, YY = X0 / 1e3 + (np.arange(2290) + .5) * .02, Y0 / 1e3 - (np.arange(3400) + .5) * .02


# ---------------------------------------------------------------- Fig. 1
SINIF = [("Quaternary deposits", {"Q", "Q1"}, "#f1ecc9"), ("Quaternary pyroclastics", {"Qp"}, "#f0c3cf"), ("Pliocene ignimbrite (mainly Kızılkaya)", {"plp"}, "#e07a5f"),
         ("Miocene to Pliocene ignimbrites", {"m3plp", "m3p"}, "#f3c58b"), ("Lacustrine and clastic sediments", {"m3pl", "pl", "ol", "olm1"}, "#a9cfe8"),
         ("Lavas", {"m3b", "m3a", "m3q", "Qa", "m2b"}, "#8f7bb0"), ("Basement", {"?5", "?5-6", "mr"}, "#9db39a")]
YER = [("Avanos", 660.926, 4286.0, 0), ("Göreme", 659.166, 4278.759, 0), ("Ürgüp", 666.394, 4277.457, 0), ("Mustafapaşa", 665.223, 4272.253, 0),
       ("Karlık", 672.962, 4269.7, 0), ("Şahinefendi", 669.967, 4259.72, 0), ("Soğanlı", 674.0, 4245.0, 0)]


def iha_sinir():
    """drone mozaiginin kapsamasi (50 m), yalniz okunur"""
    import rasterio
    with rasterio.open(os.path.join(os.path.dirname(KOK), "kaya-dusmesi", "00_veri", "dsm_mozaik_1m.tif")) as s:
        a = s.read(1, out_shape=(s.height // 50, s.width // 50))
        T = s.transform
    v = ndi.binary_closing(np.isfinite(a) & (a > -1000), iterations=2)
    v = ndi.binary_fill_holes(np.pad(v, 1))
    x = (T.c + (np.arange(v.shape[1]) - .5) * 50) / 1e3
    y = (T.f - (np.arange(v.shape[0]) - .5) * 50) / 1e3
    return x, y, v.astype(float)


def fig1():
    d, g, kz, Z = girdi()
    y7 = np.load(os.path.join(A7, "yuzey10.npz"))
    iz, bi = json.load(open(os.path.join(A7, "izgara.json"))), json.load(open(os.path.join(A7, "birim.json"), encoding="utf-8"))
    B = y7["B"][::2, ::2]
    r0, c0 = round((Y0 - iz["y0"]) / DX), round((iz["x0"] - X0) / DX)
    bt = np.zeros(Z.shape, np.uint8)
    h, w = min(B.shape[0], 3400 - r0), min(B.shape[1], 2290 - c0)
    bt[r0:r0 + h, c0:c0 + w] = B[:h, :w]
    renk = np.ones((256, 3))
    for k, v in bi.items():
        for _, s, c in SINIF:
            if v[0] in s:
                renk[int(k)] = matplotlib.colors.to_rgb(c)
    hs, tl = kabartma(Z), d["talep"]
    im = kapla(renk[bt], hs, .5)
    gri = kapla(np.ones(Z.shape + (3,)) * .93, hs, .5)
    im = np.where((tl & (bt > 0))[..., None], im, gri)
    su = g["A"] > 8e9
    kol = (g["A"] > 4e7) & ~su
    gol = tl & (bt == 0) & (np.abs(XX - 668.3) < 1.5)[None] & (np.abs(YY - 4268.9) < 2.2)[:, None]        # Damsa baraj golu
    im[gol] = (.62, .77, .90)
    im[ndi.binary_dilation(su, iterations=2)] = (.16, .42, .68)
    im[ndi.binary_dilation(kol, iterations=1)] = im[ndi.binary_dilation(kol, iterations=1)] * .45 + np.array((.16, .42, .68)) * .55

    fig = plt.figure(figsize=(190 * MM, 158 * MM))
    ax = fig.add_axes([.062, .062, .505, .915])
    ax.imshow(im, extent=EXT, interpolation="antialiased")
    m = d["guven"] & tl
    ax.contour(XX[::4], YY[::4], ndi.gaussian_filter(m[::4, ::4].astype(float), 1), [.5], colors=INK, linewidths=.8)
    ax.contour(XX[::4], YY[::4], np.where(ndi.binary_dilation(m, iterations=25), kz, np.nan)[::4, ::4], [.5], colors=INK, linewidths=1.3, linestyles=[(0, (3, 1.6))])
    x, y, v = iha_sinir()
    ax.contour(x, y, v, [.5], colors="white", linewidths=2.4), ax.contour(x, y, v, [.5], colors=IHA, linewidths=1.3)
    for ad, e, n, _ in YER:
        ax.plot(e, n, "o", ms=3, mfc="white", mec=INK, mew=.8, zorder=8)
        ax.annotate(ad, (e, n), xytext=(3.5, 2.5), textcoords="offset points", fontsize=7, path_effects=HALO, zorder=9)
    ax.text(657.2, 4288.1, "Kızılırmak", fontsize=7, style="italic", color="#1c4f82", path_effects=HALO, rotation=4)
    ax.text(680.6, 4286.4, "North:\nto the Kızılırmak", fontsize=7.5, fontweight="bold", ha="center", va="center", path_effects=HALO)
    ax.text(657.0, 4252.4, "South:\nto closed basins", fontsize=7.5, fontweight="bold", ha="center", va="center", path_effects=HALO)
    km(ax, (651.4, 686.2), (4234.6, 4291.8))
    cubuk(ax, 652.6, 4236.0)
    ax.annotate("N", (654.0, 4243.4), (654.0, 4239.2), ha="center", va="center", fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1), path_effects=HALO)
    ax.annotate("a", (0, 1), xycoords="axes fraction", xytext=(4, -4), textcoords="offset points", fontsize=9, fontweight="bold", va="top", path_effects=HALO)

    # b: konum
    import geopandas as gpd
    import shapely
    u = gpd.read_file(os.path.join(ARA, "Yuzey_Alani_Hesaplama", "Turkiye_mulki_idare_sinirlari (1)", "ulke_sınırı.shp"))
    kara = [q for q in shapely.ops.polygonize(shapely.ops.unary_union([shapely.set_precision(q, 100) for q in u.geometry])) if q.area > 2e10]   # Anadolu ve Trakya
    tr = gpd.GeoSeries(kara, crs=u.crs).to_crs(32636)
    bx = fig.add_axes([.60, .80, .385, .18])
    tr.simplify(1500).plot(ax=bx, color="#dcdcdc", edgecolor="#8a8a8a", lw=.5)
    bx.add_patch(Rectangle((651400 - 9000, 4234600 - 9000), 34800 + 18000, 57200 + 18000, fc="none", ec="#c0392b", lw=1.3))
    bx.text(651400 + 75000, 4262000, "Study area", fontsize=7, va="center", color="#c0392b")
    bx.set_axis_off(), harf(bx, "b", 0, .93)

    # c: taban tarihi
    cx = fig.add_axes([.668, .497, .315, .255])
    for k, u, lw in (("E", "U49", 2), ("O", "U33", 4), ("G", "U03", 1.7)):   # kosularin kendi nehir cikisi kotu (kosu.csv)
        r = pd.read_csv(os.path.join(A10, "kume", u, "kosu.csv"))
        h_ = r.nehir - r.nehir.iloc[-1]
        cx.plot(r.once, h_, "-", color=TARIH[k][1], lw=lw, solid_capstyle="round", solid_joinstyle="round")
        cx.plot(r.once[0], h_[0], "o", ms=5, color=TARIH[k][1], mec="white", mew=.8, zorder=5)
        cx.annotate("start " + TARIH[k][0], (r.once[0], h_[0]), xytext=(0, 6) if k != "G" else (4, 5), textcoords="offset points", ha="left", fontsize=7, fontweight="bold")
    cx.set(xlim=(5.5, 0), ylim=(0, 290), xlabel="Age (Ma)", ylabel="Kızılırmak above\npresent bed (m)")
    cx.grid(axis="y", color=GRID, lw=.5), cx.set_axisbelow(True), harf(cx, "c", -.2)

    lx = fig.add_axes([.60, .03, .39, .40])
    lx.set_axis_off()
    el = [Patch(fc=kapla(np.array(matplotlib.colors.to_rgb(c))[None, None], np.array([[.78]]), .5)[0, 0], ec="#8a8a8a", lw=.4, label=a) for a, _, c in SINIF]
    el += [Line2D([], [], color=INK, lw=.8, label="Plateau level reconstructed (821 km²)"), Line2D([], [], color=INK, lw=1.3, ls=(0, (3, 1.6)), label="Divide between the two halves"),
           Line2D([], [], color=IHA, lw=1.4, label="Drone surface models"), Line2D([], [], color="#296bad", lw=1.6, label="Streams")]
    lx.legend(handles=el, loc="upper left", handlelength=1.7, labelspacing=.55, borderaxespad=0, fontsize=7.2)
    yaz(fig, 1)


# ---------------------------------------------------------------- Fig. 2
def fig2():
    d, g, kz, Z = girdi()
    m, S0, T2 = d["guven"] & d["talep"], g["S0"].astype(float), g["T2"].astype(float)
    D = np.where(m, S0 - Z, np.nan)
    hs = kabartma(Z)
    im = kapla(ASIN(np.clip(np.nan_to_num(D) / 350, 0, 1))[..., :3], hs, .4)
    im = np.where(m[..., None], im, kapla(np.ones(Z.shape + (3,)) * .95, hs, .35))
    fig = plt.figure(figsize=(190 * MM, 150 * MM))
    ax = fig.add_axes([.062, .15, .43, .82])
    ax.imshow(im, extent=EXT, interpolation="antialiased")
    ax.contour(XX[::4], YY[::4], np.where(ndi.binary_dilation(m, iterations=25), kz, np.nan)[::4, ::4], [.5], colors=INK, linewidths=1.1, linestyles=[(0, (3, 1.6))])
    KES = (("A", 4263.0, 658.5, 678.5), ("B", 4251.0, 660.0, 680.0))
    for h, n, a, b in KES:
        ax.plot([a, b], [n, n], "-", color="white", lw=2.6), ax.plot([a, b], [n, n], "-", color="#0e3d7e", lw=1.3)
        for x, t, ha in ((a - .3, h, "right"), (b + .3, h + "\u2032", "left")):
            ax.text(x, n, t, ha=ha, va="center", fontsize=8, fontweight="bold", color="#0e3d7e", path_effects=HALO)
    km(ax, (651.4, 686.2), (4234.6, 4286.6)), cubuk(ax, 652.6, 4236.0)
    ax.annotate("a", (0, 1), xycoords="axes fraction", xytext=(4, -4), textcoords="offset points", fontsize=9, fontweight="bold", va="top", path_effects=HALO)
    ca = fig.add_axes([.13, .062, .30, .014])
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 350), ASIN), cax=ca, orientation="horizontal", extend="max")
    cb.set_label("Lowering below the plateau surface (m)", labelpad=2), cb.outline.set_linewidth(.4)

    # b, c: kesitler
    for (h, n, a, b), yer, hr in zip(KES, ([.585, .735, .40, .225], [.585, .435, .40, .225]), "bc"):
        kx = fig.add_axes(yer)
        r = int((Y0 / 1e3 - n) / .02)
        s = slice(int((a - X0 / 1e3) / .02), int((b - X0 / 1e3) / .02))
        x = (np.arange(s.stop - s.start) + .5) * .02
        z, u, t, w = Z[r, s], S0[r, s], T2[r, s], m[r, s]
        tab = 1150 if h == "A" else 1200
        kx.fill_between(x, tab, z, color="#cfc8bd", lw=0)
        kx.fill_between(x, t, z, where=w & (z > t), color="#e07a5f", lw=0)
        kx.fill_between(x, z, u, where=w, color="#f7dca6", lw=0)
        kx.plot(x, np.where(w, u, np.nan), "-", color="#a94f22", lw=1.2)
        kx.plot(x, z, "-", color=INK, lw=.8)
        kx.set(xlim=(0, b - a), ylim=(tab, tab + 520), ylabel="Elevation (m)")
        kx.text(.008, .965, h, transform=kx.transAxes, fontweight="bold", fontsize=8, color="#0e3d7e", va="top"), kx.text(.992, .965, h + "\u2032", transform=kx.transAxes, fontweight="bold", fontsize=8, color="#0e3d7e", va="top", ha="right")
        if h == "B":
            kx.set_xlabel("Distance (km)")
        harf(kx, hr, -.135)
        if h == "A":
            kx.legend(handles=[Line2D([], [], color="#a94f22", lw=1.4, label="Rebuilt plateau"), Patch(fc="#f7dca6", label="Removed"), Patch(fc="#e07a5f", label="Caprock left")],
                      loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.3, columnspacing=1.1, borderaxespad=.2, fontsize=7)

    J = json.load(open(os.path.join(A10, "hacim", "hacim.json")))
    v = np.load(os.path.join(A10, "hacim", "diskler.npz"))["v"]
    v = v[v[:, 1] == 1]
    ex = fig.add_axes([.585, .072, .20, .25])
    rg = np.random.default_rng(1)
    i = rg.choice(len(v), 9000, replace=False, p=(lambda q: q / q.sum())(1 / np.bincount(v[:, 0].astype(int))[v[:, 0].astype(int)]))
    ex.plot((v[i, 7] + rg.uniform(-50, 50, len(i))) / 1e3, v[i, 5], ".", ms=.9, color="#b9b9b9", mew=0, rasterized=True)
    x, bi, si = (np.array(J[k]) for k in ("uzaklik", "yanlilik", "yayilim"))
    ex.fill_between(x / 1e3, bi - 1.645 * si, bi + 1.645 * si, color=BOLGE["egitim"], alpha=.22, lw=0, label="90% range"), ex.plot(x / 1e3, bi, "-", color=BOLGE["egitim"], lw=1.8, label="Median")
    ex.axhline(0, color="#8a8a8a", lw=.6)
    ex.set(xlim=(0, 2.4), ylim=(-50, 50), xlabel="Distance to nearest remnant (km)", ylabel="Predicted \u2212 true level (m)"), harf(ex, "d", -.25)
    ex.legend(loc="lower left", ncol=2, handlelength=1.2, columnspacing=1, borderaxespad=.1, fontsize=6.8)
    fx = fig.add_axes([.86, .072, .125, .25])
    for k, (ad, et) in enumerate((("butun", "All"), ("kuzey", "North"), ("guney", "South"))):
        j = J[ad]
        lo, hi = min(j["yapisal"][0], j["hacim"][0]), max(j["yapisal"][1], j["hacim"][2])
        fx.plot([k, k], j["yapisal"], "-", color="#a94f22", lw=1.4, solid_capstyle="butt"), fx.plot([k, k], [j["hacim"][0], j["hacim"][2]], "-", color="#eeb266", lw=5, solid_capstyle="butt")
        fx.plot(k, j["merkez"], "o", ms=4, color=INK, mec="white", mew=.7)
        fx.text(k, hi + 1.6, f"{j['merkez']:.0f}", ha="center", fontsize=7.5, fontweight="bold")
        assert lo >= 0
    fx.set(xlim=(-.5, 2.5), ylim=(0, 72), ylabel="Removed volume (km³)"), fx.set_xticks(range(3), ["All", "North", "South"]), harf(fx, "e", -.42)
    fx.grid(axis="y", color=GRID, lw=.5), fx.set_axisbelow(True)
    yaz(fig, 2)


# ---------------------------------------------------------------- Fig. 3
def fig3():
    from a7b_sinama import beceri, boot, tahmin
    t = pd.read_csv(os.path.join(A7, "pencere.csv"), low_memory=False)
    s7 = pd.read_csv(os.path.join(A7, "sinama.csv"))
    an = (t.gecerli_iha == 1) & (t.guven_bilinen >= .5) & t.D2_iha.notna() & (t.guven >= .5)
    a3 = t[an].reset_index(drop=True)
    eg, bt, ye = t[t.egitim.astype(bool)], a3[a3.bolge_iha == "Bati"], t[t.uzak.astype(bool) & (t.kume == "ana") & (t.D2 >= 20)]
    d, g, kz, Z = girdi()
    fig = plt.figure(figsize=(190 * MM, 118 * MM))
    ax = fig.add_axes([.062, .10, .345, .865])
    ax.imshow(kapla(np.ones(Z.shape + (3,)) * .97, kabartma(Z), .5), extent=EXT, interpolation="antialiased")
    for x, c in ((ye, BOLGE["yeni"]), (bt, BOLGE["bati"]), (eg[eg.D2 >= 20], BOLGE["egitim"])):
        ax.scatter(x.E / 1e3, x.N / 1e3, s=1.45, marker="s", c=c, lw=0, alpha=.85, rasterized=True)
    km(ax, (651.4, 686.2), (4234.6, 4286.6)), cubuk(ax, 652.6, 4236.0)
    ax.annotate("a", (0, 1), xycoords="axes fraction", xytext=(4, -4), textcoords="offset points", fontsize=9, fontweight="bold", va="top", path_effects=HALO)
    KN = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325]
    for yr, k, et, hr in (([.475, .60, .205, .35], "egim_med", "Median slope (°)", "b"), ([.475, .10, .205, .35], "rolyef", "Relief in 200 m window (m)", "c")):
        bx = fig.add_axes(yr)
        for x, c in ((ye, BOLGE["yeni"]), (bt, BOLGE["bati"]), (eg, BOLGE["egitim"])):
            b = np.digitize(x.D2, KN) - 1
            q = np.array([[(KN[i] + KN[i + 1]) / 2, *np.percentile(x[k][b == i], (25, 50, 75))] for i in range(len(KN) - 1) if (b == i).sum() >= 25])
            bx.fill_between(q[:, 0], q[:, 1], q[:, 3], color=c, alpha=.16, lw=0), bx.plot(q[:, 0], q[:, 2], "-", color=c, lw=1.8)
        bx.set(xlim=(0, 325), ylim=(0, None), ylabel=et), bx.grid(axis="y", color=GRID, lw=.5), bx.set_axisbelow(True), harf(bx, hr, -.25)
        bx.set_xlabel("Lowering below plateau (m)")
    # d: beceri
    sat, a4 = [], a3[a3.D2 >= 20]                                  # butun sinamalar ayni kosulda: yalniz asinmis pencere (a7e_bolge_asinmis.py)
    for ad, b in (("Damsa valley", "Damsa_guney"), ("Karlık", "Karlik"), ("Western part", "Bati")):
        e, x = a4[a4.bolge_iha != b], a4[a4.bolge_iha == b].reset_index(drop=True)
        r = [ad, BOLGE["bati"] if b == "Bati" else BOLGE["egitim"]]
        for y in ("egim_med", "rolyef_l"):
            q = beceri(x, y, tahmin(e, x, y, "D2"), e[y].mean())
            r.append((1 - q.m.sum() / q.o.sum(), *np.percentile(boot(q, np.random.default_rng(1)), (2.5, 97.5))))
        sat.append(r)
        print(ad, [np.round(v, 2) for v in r[2:]])
    al = lambda k, y: tuple(s7[(s7.kume == k) & (s7.olcu == y) & (s7.koord == "D2")][["beceri", "alt95", "ust95"]].iloc[0])
    sat.append(["New area, all", BOLGE["yeni"], al("ana", "egim_med"), al("ana", "rolyef_l")])
    for p in ("K33-c2", "K33-c3", "K33-c4", "K34-d4", "L33-b1", "L33-b2", "L33-b3", "L34-a1"):
        sat.append(["sheet " + p, BOLGE["yeni"], al("ana_" + p, "egim_med"), al("ana_" + p, "rolyef_l")])
    y0 = np.array([0, 1, 2, 3.7, 4.9, 5.7, 6.5, 7.3, 8.1, 8.9, 9.7, 10.5])
    for q, (yr, et) in enumerate((([.80, .10, .088, .80], "Slope"), ([.902, .10, .088, .80], "Relief"))):
        dx = fig.add_axes(yr)
        dx.axvspan(-9, 0, color="#f3f3f3", lw=0), dx.axvline(0, color="#8a8a8a", lw=.8)
        for y, r in zip(y0, sat):
            b, lo, hi = r[2 + q]
            ana = not r[0].startswith("sheet")
            dx.plot([max(lo, -2.5), hi], [y, y], "-", color=r[1], lw=1.8 if ana else 1, alpha=1 if ana else .75), dx.plot(b, y, "o", color=r[1], ms=4.2 if ana else 3, mec="white", mew=.7)
        dx.set(xlim=(-2.5, 1), ylim=(11.1, -.7)), dx.set_xticks([-2, -1, 0, 1]), dx.set_title(et, fontsize=7.5, pad=3)
        dx.set_yticks(y0, [r[0] for r in sat] if q == 0 else []), dx.tick_params(axis="y", length=0, labelcolor=INK, pad=2)
        dx.spines["left"].set_visible(False)
        if q == 0:
            harf(dx, "d", -1.25, 1.0)
    fig.text(.894, .022, "Skill (0 = no better than the mean)", ha="center", fontsize=7.5)
    fig.legend(handles=[Patch(fc=BOLGE["egitim"], label="Training valleys"), Patch(fc=BOLGE["bati"], label="Western part"), Patch(fc=BOLGE["yeni"], label="New area")], loc="upper left", bbox_to_anchor=(.47, 1.005), ncol=3,
               handlelength=1, columnspacing=1, handletextpad=.4, fontsize=7)
    yaz(fig, 3)


# ---------------------------------------------------------------- Fig. 4
UC = (("U49", "Run 49, start 5.2 Ma"), ("U20", "Run 20, start 2.7 Ma"), ("U60", "Run 60, start 5.2 Ma"))
UR = {"U49": "#257de0", "U20": "#f47230", "U60": "#6a4ce2"}


def fig4():
    d, g, kz, Z = girdi()
    m, S0 = d["guven"] & d["talep"], g["S0"].astype(float)
    Zs = [("Observed", Z)] + [(ad, np.load(os.path.join(A10, "kume", u, "z_00.npy")).astype(float)) for u, ad in UC]
    fig = plt.figure(figsize=(190 * MM, 136 * MM))
    for k, (ad, z) in enumerate(Zs):
        ax = fig.add_axes([.012 + k * .247, .385, .24, .60])
        hs = kabartma(z)
        im = kapla(ASIN(np.clip((S0 - z) / 350, 0, 1))[..., :3], hs, .4)
        ax.imshow(np.where(m[..., None], im, 1.0)[::2, ::2], extent=EXT, interpolation="antialiased")
        ax.contour(XX[::4], YY[::4], np.where(ndi.binary_dilation(m, iterations=5), kz, np.nan)[::4, ::4], [.5], colors=INK, linewidths=.8, linestyles=[(0, (3, 1.6))])
        km(ax, (651.4, 684.4), (4234.6, 4286.6), etiket=False), ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ad, fontsize=8, pad=3, fontweight="bold" if k == 0 else "normal"), ax.annotate("abcd"[k], (0, 1), xycoords="axes fraction", xytext=(2, -2), textcoords="offset points", fontsize=9, fontweight="bold", va="top")
        if k == 0:
            cubuk(ax, 652.0, 4236.0, 10)
    ca = fig.add_axes([.36, .392, .30, .012])
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 350), ASIN), cax=ca, orientation="horizontal", extend="max")
    cb.set_label("Lowering below the plateau surface (m)", labelpad=2), cb.outline.set_linewidth(.4)
    q = np.linspace(0, 350, 351)
    F = lambda v: np.searchsorted(np.sort(v), q, "right") / len(v)
    for k, (ad, w) in enumerate((("Whole area", m), ("North", m & kz), ("South", m & ~kz))):
        bx = fig.add_axes([.065 + k * .325, .072, .27, .21])
        for (u, a), (_, z) in zip(UC, Zs[1:]):
            bx.plot(q, F((S0 - z)[w]), "-", color=UR[u], lw=1.5, label=a.split(",")[0])
        bx.plot(q, F((S0 - Z)[w]), "-", color=INK, lw=2.2, label="Observed")
        bx.set(xlim=(0, 350), ylim=(0, 1.0), xlabel="Lowering (m)", ylabel="Share of area" if k == 0 else ""), bx.set_title(ad, fontsize=7.5, pad=3)
        bx.grid(axis="y", color=GRID, lw=.5), bx.set_axisbelow(True), harf(bx, "efg"[k], -.16)
        if k == 0:
            bx.legend(loc="lower right", handlelength=1.4, labelspacing=.3, borderaxespad=.2)
    yaz(fig, 4)


# ---------------------------------------------------------------- Fig. 5
def uyeler():
    T = pd.read_csv(os.path.join(SON, "olcu.csv"))
    return T[(T.dt == 1000) & (T.bas == "P") & T.gecerli].reset_index(drop=True)


def fig5():
    T = uyeler()
    fig, ax = plt.subplots(1, 2, figsize=(190 * MM, 84 * MM))
    fig.subplots_adjust(left=.075, right=.985, bottom=.135, top=.86, wspace=.24)
    for a, k in zip(ax, ("B1", "sapma")):
        if k == "B1":
            a.add_patch(Rectangle((.7, .7), .6, .6, fc="#bfe0b8", ec="#4b7a45", lw=.6)), a.axvspan(.7, 1.3, color="#f2f7f0", lw=0, zorder=0), a.axhspan(.7, 1.3, color="#f2f7f0", lw=0, zorder=0)
            a.plot([1e-3, 20], [1e-3, 20], "-", color="#b9b9b9", lw=.8, zorder=1)
        for t in "GOE":
            for o, mk in (("sabit", "o"), ("coken", "^")):
                x = T[(T.tarih == t) & (T.ova == o)]
                a.plot(x[f"kuzey_{k}"], x[f"guney_{k}"], mk, ms=5.4, mfc=TARIH[t][1], mec="white", mew=.7, ls="", zorder=3)
        for u, yon in zip(("U49", "U20", "U60"), ((-19, -3), (6, -11), (-7, 8)) if k == "B1" else ((8, -2), (8, -8), (7, 3))):
            x = T[T.ad == u].iloc[0]
            a.annotate(u[1:], (x[f"kuzey_{k}"], x[f"guney_{k}"]), xytext=yon, textcoords="offset points", fontsize=7.5, fontweight="bold", path_effects=HALO, zorder=5)
            a.plot(x[f"kuzey_{k}"], x[f"guney_{k}"], "o", ms=9, mfc="none", mec=INK, mew=.9, zorder=4)
    ax[0].set(xscale="log", yscale="log", xlim=(1.2e-3, 6), ylim=(.06, 13), xlabel="North: modelled / observed mean lowering", ylabel="South: modelled / observed mean lowering")
    ax[0].set_xticks([.01, .1, 1], ["0.01", "0.1", "1"]), ax[0].set_yticks([.1, 1, 10], ["0.1", "1", "10"])
    ax[0].text(.0016, .97, "accepted \u00b130%", fontsize=6.8, color="#4b7a45", va="center")
    ax[1].plot([0, 9.5], [0, 9.5], "-", color="#b9b9b9", lw=.8, zorder=1)
    ax[1].set(xlim=(0, 9.5), ylim=(0, 5.6), xlabel="North: misfit", ylabel="South: misfit")
    for a, h in zip(ax, "ab"):
        harf(a, h, -.11), a.minorticks_off()
    el = [Line2D([], [], marker="s", ls="", ms=6, color=TARIH[t][1], label=f"start {TARIH[t][0]}") for t in "EOG"]
    el += [Line2D([], [], marker=mk, ls="", ms=5.4, color="#8a8a8a", label=l) for mk, l in (("o", "basins always at present depth"), ("^", "basins subside to present depth"))]
    el += [Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec=INK, mew=.9, label="three best runs")]
    fig.legend(handles=el, loc="upper center", ncol=6, columnspacing=1.5, handletextpad=.3, bbox_to_anchor=(.52, 1.0))
    yaz(fig, 5)


# ---------------------------------------------------------------- Fig. 6
ETKEN = [("K_tuf", "Tuff erodibility"), ("yayinim_kat", "Hillslope diffusivity"), ("sure", "Duration since start"), ("ova_coken", "Basins subside"), ("E_tuf", "Bare-tuff lowering rate"),
         ("oran_kapak", "Caprock / tuff erodibility"), ("yamac_esik", "Slope threshold"), ("esik_kapak", "Caprock stream threshold")]


def fig6():
    T, I, E = uyeler(), pd.read_csv(os.path.join(SON, "ikiz.csv")), pd.read_csv(os.path.join(SON, "etken.csv"))
    t = T.set_index("ad").tarih
    sira = "EOG"
    M = np.array([[((t[I.gercek].values == a) & (t[I.bulunan].values == b)).sum() for b in sira] for a in sira])
    print(M, "dogru", np.trace(M), "/", M.sum())
    fig = plt.figure(figsize=(190 * MM, 128 * MM))
    ax = fig.add_axes([.105, .60, .27, .34])
    cm = LinearSegmentedColormap.from_list("m", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be"])
    ax.imshow(M / M.sum(1, keepdims=True), cmap=cm, vmin=0, vmax=.75, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=11, fontweight="bold" if i == j else "normal", color="white" if M[i, j] / M[i].sum() > .5 else INK)
            if i == j:
                ax.add_patch(Rectangle((j - .48, i - .48), .96, .96, fc="none", ec=INK, lw=1.2))
    ax.set_xticks(range(3), [TARIH[k][0] for k in sira]), ax.set_yticks(range(3), [TARIH[k][0] for k in sira]), ax.tick_params(length=0)
    ax.set_xlabel("Start date recovered from form"), ax.set_ylabel("True start date of the run")
    ax.set_title(f"70 runs, independent settings: {np.trace(M)} correct", fontsize=7.5, pad=5)
    [s.set_visible(False) for s in ax.spines.values()], harf(ax, "a", -.27, 1.02)
    # b: dengeli ikiz sinamasi (asama10\\esli\\hukum.txt)
    h = open(os.path.join(A10, "esli", "hukum.txt"), encoding="utf-8").read()
    ax = fig.add_axes([.655, .60, .325, .34])
    ax.axvspan(80, 100, color="#e4f2e1", lw=0), ax.axvline(100 / 3, color="#8a8a8a", lw=.9, ls=(0, (3, 2)))
    for i, (k, ad) in enumerate((("M1", "Misfit (five measures)"), ("M2", "Incision along streams"), ("M3", "Map of mean lowering"), ("M4", "Wasserstein distance"))):
        n, o, lo, hi = (float(q) for q in re.search(k + r": dogru (\d+)/54 = ([\d.]+) \[([\d.]+), ([\d.]+)\]", h).groups())
        ax.plot([100 * lo, 100 * hi], [i, i], "-", color=BOLGE["egitim"], lw=1.8, solid_capstyle="round"), ax.plot(100 * n / 54, i, "o", ms=5.5, color=BOLGE["egitim"], mec="white", mew=.7)
        ax.annotate(f"{n:.0f} of 54", (100 * n / 54, i), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
    ax.set(xlim=(0, 100), ylim=(3.6, -.75), xlabel="Start date recovered (%)"), ax.set_yticks(range(4), ["Misfit (five measures)", "Incision along streams", "Map of mean lowering", "Wasserstein distance"])
    ax.tick_params(axis="y", length=0, labelcolor=INK), ax.spines["left"].set_visible(False)
    ax.text(100 / 3 - 1.5, 3.5, "chance", ha="right", va="bottom", fontsize=7, color=INK2), ax.text(90, 3.5, "readable", ha="center", va="bottom", fontsize=7, color="#3f7a3a")
    ax.set_title("54 paired runs, same settings for every date", fontsize=7.5, pad=5), harf(ax, "b", -.62, 1.02)
    for k, (yer, ad) in enumerate((("butun", "Whole area"), ("kuzey", "North"), ("guney", "South"))):
        bx = fig.add_axes([.225 + k * .262, .085, .235, .37])
        bx.axvspan(-.3, .3, color="#f3f3f3", lw=0), bx.axvline(0, color="#8a8a8a", lw=.8)
        for i, (e, _) in enumerate(ETKEN):
            r = E[(E.yer == yer) & (E.olcu == "B1") & (E.etken == e)].iloc[0]
            c = BOLGE["egitim"] if r.belirgin else "#a3a3a3"
            bx.plot([r.alt, r.ust], [i, i], "-", color=c, lw=1.8, solid_capstyle="round"), bx.plot(r.r, i, "o", ms=5, color=c, mec="white", mew=.7)
        bx.set(xlim=(-1.05, 1.05), ylim=(7.6, -.6)), bx.set_xticks([-1, 0, 1]), bx.set_title(ad, fontsize=7.5, pad=5)
        bx.set_yticks(range(8), [a for _, a in ETKEN] if k == 0 else []), bx.tick_params(axis="y", length=0, labelcolor=INK), bx.spines["left"].set_visible(False)
        if k == 0:
            harf(bx, "c", -.72, 1.02)
    fig.text(.605, .018, "Partial rank correlation with mean lowering", ha="center", fontsize=7.5)
    yaz(fig, 6)


# ---------------------------------------------------------------- Fig. 7
def fig7():
    F, T = pd.read_csv(os.path.join(SON, "gelecek.csv")), uyeler().set_index("ad")
    d, g, kz, Z = girdi()
    fig = plt.figure(figsize=(190 * MM, 92 * MM))
    for k, (kol, et, ust) in enumerate((("kapak_km2", "Caprock-covered plateau (km²)", 520), ("alcalma", "Further mean lowering (m)", 160))):
        ax = fig.add_axes([.07 + k * .315, .12, .235, .745])
        for a, x in F.groupby("uye"):
            t = T.tarih[a]
            ax.plot(x.t, x[kol], ls="-" if T.ova[a] == "sabit" else (0, (4, 1.5)), color=TARIH[t][1], lw=1.7)
        ax.axvline(1, color="#8a8a8a", lw=.7, ls=":")
        v = F[F.t.round(1) == 1][kol]
        ax.plot([1, 1], [v.min(), v.max()], "-", color=INK, lw=1.3, zorder=6)
        [ax.plot([.95, 1.05], [q, q], "-", color=INK, lw=1.3, zorder=6) for q in (v.min(), v.max())]
        ax.annotate(f"{v.min():.0f}-{v.max():.0f}", (1, v.max()), xytext=(4, 7) if k == 0 else (-4, 5), textcoords="offset points", ha="left" if k == 0 else "right", fontsize=8, fontweight="bold", path_effects=HALO)
        ax.set(xlim=(0, 3), ylim=(0, ust), xlabel="Time from now (Myr)", ylabel=et), ax.grid(axis="y", color=GRID, lw=.5), ax.set_axisbelow(True), harf(ax, "ab"[k], -.24)
    # c: 1 milyon yil sonra kapakli platonun kac denemede kaldigi
    T2, tl = d["T2"].astype(float), d["talep"]
    kap = tl & np.isfinite(T2) & (d["SERT"] == np.inf)
    n = sum((kap & (np.load(os.path.join(A10, "gelecek", a, "z_10.npy")) >= T2)).astype(int) for a in F.uye.unique())
    bugun = kap & (Z >= T2)
    print("bugun", bugun.sum() * 4e-4, "km2; 8/8 kalan", (bugun & (n == 8)).sum() * 4e-4, "0/8", (bugun & (n == 0)).sum() * 4e-4)
    sn = np.where(n == 0, 0, np.where(n <= 4, 1, np.where(n < 8, 2, 3)))
    rk = np.array([matplotlib.colors.to_rgb(c) for c in ("#fbd9c3", "#e58a4c", "#8fc3a0", "#2f6b46")])
    hs = kabartma(Z)
    im = np.where(bugun[..., None], kapla(rk[sn], hs, .4), kapla(np.ones(Z.shape + (3,)) * .97, hs, .35))
    ax = fig.add_axes([.675, .035, .32, .905])
    ax.imshow(im, extent=EXT, interpolation="antialiased"), km(ax, (651.4, 686.2), (4234.6, 4286.6), etiket=False), ax.set_xticks([]), ax.set_yticks([]), cubuk(ax, 679.6, 4236.0)
    ax.annotate("c", (0, 1), xycoords="axes fraction", xytext=(-9, -1), textcoords="offset points", fontsize=9, fontweight="bold", va="top")
    ax.legend(handles=[Patch(fc=rk[i], ec="#8a8a8a", lw=.4, label=l) for i, l in ((3, "all 8 runs"), (2, "5 to 7"), (1, "1 to 4"), (0, "none"))], title="Today's plateau\nkept after 1 Myr in", title_fontsize=7, loc="upper left",
              bbox_to_anchor=(.0, 1.0), frameon=True, facecolor="white", framealpha=.9, edgecolor="none", handlelength=1.1, labelspacing=.3, fontsize=7)
    fig.legend(handles=[Line2D([], [], color=TARIH[t][1], lw=2, label=f"start {TARIH[t][0]}") for t in "EOG"] + [Line2D([], [], color=INK2, lw=1.4, ls=l, label=a) for l, a in (("-", "basins fixed"), ((0, (4, 1.5)), "basins subside"))],
               loc="upper left", bbox_to_anchor=(.06, 1.0), ncol=5, columnspacing=1.3, handlelength=1.8, handletextpad=.4)
    yaz(fig, 7)


if __name__ == "__main__":
    for n in [a for a in sys.argv[1:] if a.isdigit()]:
        globals()[f"fig{n}"]()
