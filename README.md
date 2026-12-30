# How much was eroded, but not when: data and code

Data and code for the paper *How much was eroded, but not when: testing what valley form records in a dissected ignimbrite plateau (Cappadocia, Türkiye)* by Ahmet Ertuğrul Arık. A preprint of the paper, not peer reviewed, is available on EarthArXiv: https://doi.org/10.31223/X5VV7F.

The study rebuilds a plateau from its remnants, measures the rock removed below it, and tests whether the present form of the valleys also records when erosion began. This repository holds the rebuilt surface, the model inputs, the settings and measures of all 122 model runs, the result tables and the scripts.

## Quick check

```
cd code
python check_package.py tables     # recomputes the verdicts of both model experiments from the stored measures
python prepare_inputs.py           # writes the model input files from the GeoTIFFs (about 600 MB, not tracked by git)
python check_package.py run        # repeats the first 200,000 years of one run and compares it with its log
python a10b_kume.py uye U20        # repeats one complete run
```

Python 3.10 or later with numpy, scipy, pandas, numba, rasterio, matplotlib, statsmodels, pyproj, lxml, Pillow and PyMuPDF. A complete run takes from half an hour to about two hours and needs about 2 GB of memory.

## Data

`data/rasters` holds GeoTIFFs in UTM zone 36N (EPSG:32636) at 20 m, 3,400 by 2,290 cells. Elevations are orthometric (EGM2008), in metres.

| File | Content |
|---|---|
| `present_surface` | Present surface: drone surveys resampled to 20 m where available, GEM-15 elsewhere, GLO-30 in gaps |
| `rebuilt_plateau` | Plateau surface rebuilt from its remnants |
| `lowering` | Rebuilt plateau minus present surface, inside the area analysed (821 km²) |
| `start_surface` | Starting surface of the runs: rebuilt plateau with shallow grooves along the present valleys and roughness |
| `start_surface_no_valleys` | Starting surface without the valley lines (first of the two used) |
| `past_base_*`, `present_base_*`, `*_top_lava_basement` | Elevation of the unit boundaries used by the model, for runs from the past and for runs into the future; infinite where a unit is absent |
| `status`, `base_level_rate`, `inflow_area` | Boundary conditions: 0 closed, 1 interior, 2 outlet; lowering of outlets (m per year); drainage area entering from outside (m²) |
| `drainage_area_past`, `closed_basins`, `north_part`, `reliable_plateau`, `map_area` | Drainage area on the rebuilt surface (m²) and masks. The area analysed is `reliable_plateau` and `map_area` together |

| Folder | Content |
|---|---|
| `data/asama7` | Test of form against lowering. `pencere.csv`: all 200 m windows; `sinama.csv`: skill values |
| `data/asama9` | The 14 earlier runs, used only to choose parameter ranges |
| `data/asama10/uyeler.csv` | Settings of the 72 runs |
| `data/asama10/kume/<run>` | Log (`kosu.csv`), validity (`bitti.json`) and measures (`olcu.json`) of each run |
| `data/asama10/sonuc` | Measures of all runs, twin test, correlations, future scenarios and verdicts |
| `data/asama10/esli` | The 50 paired runs in the same form; their rules are given in Section S9 of the supplementary material |
| `data/asama10/hacim` | Removed volume: plateau remnants, hidden patches, error model and results |

The final surfaces of the 122 runs (3.8 GB) are not included; `a10b_kume.py` and `a10f_esli.py` produce them again.

### Column names

| Turkish | English | Turkish | English |
|---|---|---|---|
| `uye`, `ad` | run | `alcalma` | mean lowering (m) |
| `tarih` G / O / E | start 2.7 / 3.5 / 5.2 million years ago | `sapma` | misfit |
| `ova` sabit / coken | closed basins fixed / subsiding | `gecen` | measures passed |
| `K_tuf` | erodibility of the tuff | `gecerli` | valid |
| `oran_kapak` | erodibility of the caprock relative to the tuff | `butun`, `kuzey`, `guney` | whole area, north, south |
| `esik_kapak` | incision threshold of the caprock | `egim_med` | median slope (degrees) |
| `E_tuf` | lowering rate of bare tuff | `rolyef`, `rolyef_l` | relief (m) and its logarithm |
| `yamac_esik` | limiting slope of tuff hillslopes | `D2` | lowering of the window (m) |
| `yayinim_kat` | factor on diffusivities | `pafta` | 1:25,000 map sheet |

B1 to B5 are the five measures in the order given in the paper.

## Code

Comments are in Turkish. Scripts marked with an asterisk need source data that are not distributed here.

| Script | Step of the paper |
|---|---|
| `a7a`*, `a7b`*, `a7e`, `a7f` | Section 3.2: surfaces and windows; test of form against lowering; eroded windows only; repetition with the final surface |
| `a1a`*, `a1b`*, `a1c`*, `a1d` | Helper functions used by the scripts above |
| `a8b` | The landscape evolution model |
| `a8c`*, `a9a`*, `a9h`*, `b3`* | Model inputs: units, rebuilt plateau, present surface, comparison of elevation models |
| `a9b`, `a9c` | River histories, caprock threshold, the five measures |
| `a10a`, `a10b`, `a10d` | Section 3.3: settings of the 72 runs, runs, verdicts |
| `a10e` | Repeated runs with a shorter time step and other starting surfaces; future scenarios |
| `a10f`, `a10g`, `a10i` | Paired runs, their verdicts and what was examined afterwards |
| `a10c`, `a10c2`, `a10h` | Section 3.1: error of the rebuilt plateau and removed volume |
| `m1`*, `m2`, `m2b`, `m4` | Figures, supplementary tables and additional checks |

## Sources and licences

The code is released under the MIT licence (`LICENSE`), the data under Creative Commons Attribution 4.0 (`LICENSE-DATA`).

* GEM-15 v1.1 elevation model, Google Research, CC BY 4.0 (Batchu et al., 2026, https://doi.org/10.31223/X55N75).
* Copernicus GLO-30: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
* The unit boundaries follow the 1:100,000 geological maps of the General Directorate of Mineral Research and Exploration of Türkiye (MTA) and the map of Sayın (2008). The maps themselves are not redistributed.
* The full-resolution drone models are not included; the 20 m surface contains them.
