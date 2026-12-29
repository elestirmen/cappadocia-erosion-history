"""Rebuild the model input files (girdi20.npz, girdi9.npz, z_00.npy, a_00.npy, kuzey.npy) from the GeoTIFFs in data/rasters.
Run once before any script that needs surfaces:  python prepare_inputs.py"""
import os

import numpy as np
import rasterio

from ortak import KOK

R, G = os.path.join(KOK, "rasters"), os.path.join(KOK, "asama9", "g15")


def oku(ad, tip=None):
    with rasterio.open(os.path.join(R, ad + ".tif")) as s:
        a = s.read(1)
    return a.astype(tip) if tip else a


def main():
    os.makedirs(os.path.join(G, "kare"), exist_ok=True)
    z = oku("present_surface")
    np.save(os.path.join(G, "kare", "z_00.npy"), z)
    np.save(os.path.join(G, "kuzey.npy"), oku("north_part", bool))
    np.savez(os.path.join(G, "girdi20.npz"), Z=z, T1=oku("present_base_kizilkaya"), T2=oku("present_base_caprock"), T3=oku("present_base_soft_tuff"),
             SERT=oku("present_top_lava_basement"), durum=oku("status"), taban=oku("base_level_rate"), A0=oku("inflow_area"),
             guven=oku("reliable_plateau", bool), talep=oku("map_area", bool))
    np.savez(os.path.join(G, "girdi9.npz"), S0=oku("rebuilt_plateau"), ZP=oku("start_surface"), ZR=oku("start_surface_no_valleys"), T1=oku("past_base_kizilkaya"),
             T2=oku("past_base_caprock"), T3=oku("past_base_soft_tuff"), SERT=oku("past_top_lava_basement"), graben=oku("closed_basins", bool), A=oku("drainage_area_past"))
    print("model inputs written to", G)


if __name__ == "__main__":
    main()
