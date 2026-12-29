r"""Asama 7a: genis alan (MTA KMZ'sinin kapsadigi ~1 510 km2) icin 10 m GLO-30 yuzeyi ve MTA birimleri.

Her yerde TEK kaynak GLO-30 (IHA alani dahil): egitim ve sinama alani ayni cozunurlukte olsun.
Izgara pilot penceresiyle hizali (663797, 4280390; 200 m pencerenin tam kati kadar disari), kenar payi 3 km.
Cikti asama7\: izgara.json, yuzey10.npz (Z ortometrik, egim, B MTA birim no, talep 0/1), birim.json,
kapak_aday.txt (duz MTA hucrelerinin kotu; kapak kuralini secmek icin, sekil olculerine bakilmaz)
"""
import json
import os
import zipfile

import numpy as np
import rasterio
from lxml import etree
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi
from shapely.geometry import Polygon
from shapely.ops import transform

from a1a_yuzey import GLO
from ortak import KOK

CIK = os.path.join(KOK, "asama7")
KMZ = os.path.join(KOK, "bolge", "jeoloji_talebi", "gelen_mta_formasyon", "Kapadokya_litoloji_MTA_formasyon.kmz")
NS = "{http://www.opengis.net/kml/2.2}"
X0P, Y0P, PEN = 663797.0, 4280390.0, 200.0
PAY = 3000.0


def mta():
    """[(simge, birim, poligon UTM)], [talep poligonlari]"""
    tr = Transformer.from_crs(4326, 32636, always_xy=True).transform
    kok = etree.fromstring(zipfile.ZipFile(KMZ).read("doc.kml"))

    def oku(e):
        return [tuple(map(float, c.split(",")[:2])) for c in e.text.split()]

    def pol(x):
        yol = f"{NS}LinearRing/{NS}coordinates"
        return transform(tr, Polygon(oku(x.find(f"{NS}outerBoundaryIs/{yol}")),
                                     [oku(r.find(yol)) for r in x.findall(NS + "innerBoundaryIs")])).buffer(0)
    lit, sinir = [], []
    for f in kok.iter(NS + "Folder"):
        ad = f.findtext(NS + "name")
        if ad.startswith("Litoloji"):
            continue
        if ad.startswith("Kesim"):
            sinir += [pol(x) for x in f.iter(NS + "Polygon")]
            continue
        s, b = ad.split(" – ")[0], ad.split(" – ")[1].split(" · ")[0]
        lit += [(s, b, pol(x)) for x in f.iter(NS + "Polygon")]
    return lit, sinir


def main():
    os.makedirs(CIK, exist_ok=True)
    lit, sinir = mta()
    b = np.array([g.bounds for g in sinir])
    xmin, ymin, xmax, ymax = b[:, 0].min() - PAY, b[:, 1].min() - PAY, b[:, 2].max() + PAY, b[:, 3].max() + PAY
    x0 = X0P - np.ceil((X0P - xmin) / PEN) * PEN
    y0 = Y0P + np.ceil((ymax - Y0P) / PEN) * PEN
    nc, nr = int(np.ceil((xmax - x0) / PEN)), int(np.ceil((y0 - ymin) / PEN))
    R, C = nr * 20, nc * 20
    tr = from_origin(x0, y0, 10, 10)
    src = [rasterio.open(f) for f in GLO]
    mos, mtr = merge(src)
    crs = src[0].crs
    [s.close() for s in src]
    Z = np.full((R, C), np.nan, np.float32)
    reproject(mos[0], Z, src_transform=mtr, src_crs=crs, dst_transform=tr, dst_crs="EPSG:32636",
              resampling=Resampling.bilinear, src_nodata=-32767, dst_nodata=np.nan)
    assert np.isfinite(Z).all()
    gy, gx = np.gradient(ndi.gaussian_filter(Z, 1), 10.0)
    egim = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    adlar = sorted({(s, a) for s, a, _ in lit}, key=lambda k: -sum(g.area for s, a, g in lit if (s, a) == k))
    no = {k: i + 1 for i, k in enumerate(adlar)}
    B = rasterize([(g, no[(s, a)]) for s, a, g in lit], out_shape=(R, C), transform=tr, fill=0, dtype="uint8")
    T = rasterize([(g, 1) for g in sinir], out_shape=(R, C), transform=tr, fill=0, dtype="uint8")
    np.savez_compressed(os.path.join(CIK, "yuzey10.npz"), Z=Z, egim=egim, B=B, talep=T)
    json.dump({"x0": x0, "y0": y0, "R": R, "C": C, "nr": nr, "nc": nc, "pen": PEN},
              open(os.path.join(CIK, "izgara.json"), "w"), indent=1)
    json.dump({str(i): list(k) for k, i in no.items()}, open(os.path.join(CIK, "birim.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("izgara", x0, y0, R, C, "pencere", nr, nc, "talep km2", T.sum() / 1e4)

    # kapak adaylari: duz (egim < 8) ve 2 km karede yerel yuksek (konum >= 0.75) hucrelerin kotu, birim x 10 km dilim
    mn, mx = ndi.minimum_filter(Z, 201), ndi.maximum_filter(Z, 201)
    konum = (Z - mn) / np.maximum(mx - mn, 1)
    ust = (egim < 8) & (konum >= 0.75) & (T == 1)
    sat = ["duz + yerel yuksek hucreler: birim, km2, kot p5 / p25 / p50 / p75 / p95"]
    for k in adlar:
        m = ust & (B == no[k])
        if m.sum() > 5000:
            sat.append(f"  {k[0]:6s} {k[1][:42]:42s} {m.sum() / 1e4:6.1f}  " +
                       " / ".join(f"{v:.0f}" for v in np.percentile(Z[m], [5, 25, 50, 75, 95])))
    sat.append("plp (Pliyosen piroklastik), 10 km kuzey diliminde x 10 km dogu: n km2, kot p25/p50/p75")
    plp = no[[k for k in adlar if k[0] == "plp"][0]]
    for i in range(0, R, 1000):
        for j in range(0, C, 1000):
            m = (ust & (B == plp))[i:i + 1000, j:j + 1000]
            if m.sum() > 2000:
                q = np.percentile(Z[i:i + 1000, j:j + 1000][m], [25, 50, 75])
                sat.append(f"  N {y0 - i * 10 - 10000:.0f}-{y0 - i * 10:.0f}  E {x0 + j * 10:.0f}-{x0 + j * 10 + 10000:.0f}"
                           f"  {m.sum() / 1e4:5.1f}  {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}")
    open(os.path.join(CIK, "kapak_aday.txt"), "w", encoding="utf-8").write("\n".join(sat) + "\n")
    print("\n".join(sat))


if __name__ == "__main__":
    main()
