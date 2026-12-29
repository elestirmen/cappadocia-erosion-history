r"""Ek malzemenin S9 bolumu: esli kosular (m2_ek_malzeme.py cagirir). 28 Aralik 2026."""
import json
import os
import re

import pandas as pd

import a10d_olcu as k10
import a9c_karsilastir as k9
from a10f_esli import A10, ES, isler

TAR, OVA = {"G": "2.7", "O": "3.5", "E": "5.2"}, {"sabit": "fixed", "coken": "subsiding"}
AD = {"M1": "Misfit (five measures)", "M2": "Incision along streams", "M3": "Map of mean lowering", "M4": "Wasserstein distance"}


def bolum(tab, f):
    h = open(os.path.join(ES, "hukum.txt"), encoding="utf-8").read()
    D, O = isler(), {}
    G = {k: json.load(open(os.path.join(ES, "kume", f"gercek{k}.json"))) for k in (45, 20, 55)}
    for a in D.index:
        O[a] = json.load(open(os.path.join(ES, a, "olcu.json")))
    m = ["## S9. Paired runs", "",
         "These 50 runs were planned after the 72 runs had been evaluated and after comments on a first draft. Their rules were written before any of them was started; the fourth distance was added before any had finished.", "",
         "*Dates.* For each date, the six valid runs with the lowest misfit give 18 sets of settings. Each set is run with all three dates (54 runs, 36 of them new). Each run in turn is the real landscape; candidates are the 51 runs of the other 17 sets, and the date of the nearest one is taken. "
         "Distances: (1) misfit; (2) median lowering along the present valley lines in eight logarithmic classes of drainage area from 0.1 to 1,000 km², in the north and in the south, each difference divided by the standard deviation of its class among the runs, root mean square; (3) root mean square difference of mean lowering in squares of 2 km; "
         "(4) first Wasserstein distance between the distributions of lowering, north plus south. Intervals come from 2,000 bootstrap samples of the 18 sets. For the permutation test (5,000) the dates are exchanged within each set, and *p* is multiplied by four. "
         "Verdict: *readable* if at least one distance is right in 80% of cases or more and its lower limit exceeds 60%; *partly readable* if at least one lower limit exceeds one third with *p* < 0.05; otherwise *not readable*. A candidate date for the real landscape was to be named only in the first case.", "",
         "*Basins.* In the eight runs with the lowest misfit the treatment of the closed basins is reversed. The effect counts as important if median lowering in the south falls by 20% or more and a Wilcoxon test gives *p* < 0.05.", "",
         "*Caprock.* The three best runs are repeated with a caprock of 20 and 55 m; the observed share of caprock is measured with the same thickness. The result depends on the thickness if two or more measures change their verdict or misfit changes by more than 0.5.", "",
         "Table: **Table S0.** Start date recovered in the balanced twin test. Chance is one third.", ""]
    s = []
    for k, ad in AD.items():
        n, o, lo, hi, p = re.search(k + r": dogru (\d+)/54 = ([\d.]+) \[([\d.]+), ([\d.]+)\], p x 4 ([\d.]+)", h).groups()
        e, o3, g = re.search(k + r": .*?E (\d+)/18, O (\d+)/18, G (\d+)/18", h).groups()
        s.append([ad, f"{n} of 54", f"{100 * int(n) / 54:.0f}% [{100 * float(lo):.0f}, {100 * float(hi):.0f}]", p, e, o3, g])
    m += [tab(["Distance", "Correct", "Share [95%]", "*p* (× 4)", "5.2 Ma (of 18)", "3.5 Ma (of 18)", "2.7 Ma (of 18)"], s), ""]
    s = []
    for a, b in (("G", "O"), ("O", "E"), ("G", "E")):
        x = re.search(rf"tarih {a} - {b}: sapma ortancasi ([\d.]+); 5/5 icinde kalan cift (\d+)/(\d+)", h).groups()
        s.append([f"{TAR[a]} and {TAR[b]} Ma", x[0], f"{x[1]} of {x[2]}"])
    m += ["Table: **Table S0.** Runs with the same settings and different dates, compared with each other.", "", tab(["Dates", "Median misfit", "Pairs within all five bands"], s), ""]
    o = pd.read_csv(os.path.join(ES, "ova.csv"))
    m += ["Table: **Table S0.** Pairs that differ only in the treatment of the closed basins. Mean lowering in the south (m); misfit in the south.", "",
          tab(["Run", "Start (Ma)", "Lowering, fixed", "Lowering, subsiding", "Difference (%)", "Misfit, fixed", "Misfit, subsiding"],
              [[r.uye[1:], TAR[r.tarih], f(r.sabit, 1), f(r.coken, 1), f(100 * r.fark, 0), f(r.sapma_sabit), f(r.sapma_coken)] for _, r in o.iterrows()]), ""]
    c = pd.read_csv(os.path.join(ES, "kapak.csv"))
    m += ["Table: **Table S0.** Thickness of the caprock (45 m in all other runs).", "",
          tab(["Run", "Caprock (m)", "Passed at 45 m", "Passed", "Misfit at 45 m", "Misfit", "B1", "B2", "B3", "B4", "B5"],
              [[r.uye[1:], int(r.kapak), int(r.gecen), int(r.gecen_yeni), f(r.sapma), f(r.sapma_yeni), *[f(r[f"B{i}_yeni"]) for i in range(1, 6)]] for _, r in c.iterrows()]), ""]
    s = []
    for a in D.index:
        if D.deney[a] == "E3":
            continue
        x = {y: k10.kiyas(O[a][y], G[45][y]) for y in ("butun", "kuzey", "guney")}
        s.append([D.uye[a][1:], TAR[D.tarih[a]], OVA[D.ova[a]], *[f(x["butun"][k]) for k in ("B1", "B2", "B3", "B4", "B5")], sum(k9.gecer(x["butun"])), f(k9.sapma(x["butun"])), sum(k9.gecer(x["kuzey"])), sum(k9.gecer(x["guney"]))])
    m += ["Table: **Table S0.** Measures of the 44 additional runs on dates and basins, compared with the present landscape. The settings are those of the run named in the first column (Table S3). W whole area, N north, S south.", "",
          tab(["Settings of run", "Start (Ma)", "Basins", "B1", "B2", "B3", "B4", "B5", "Passed W", "Misfit W", "Passed N", "Passed S"], s), ""]
    return m
