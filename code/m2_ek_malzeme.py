r"""Makalenin ek malzemesi: olcutler (Ingilizce) + sonuc tablolari, dogrudan CSV'lerden (yeni hesap yok). 27 Aralik 2026.
Kullanim: python -X utf8 m2_ek_malzeme.py -> Arastirma\yuzey-evrimi-kapadokya\06_Makale\Geomorphology\Supplementary_Material.md"""
import os
import re

import pandas as pd

from ortak import KOK

A10, A9, A7 = (os.path.join(KOK, k) for k in ("asama10", "asama9", "asama7"))
CIK = os.path.join(KOK, "..", "output", "Supplementary_Material.md")
f = lambda x, n=2: f"{x:.{n}f}".replace("-", "−")
TAR, OVA = {"G": "2.7", "O": "3.5", "E": "5.2"}, {"sabit": "fixed", "coken": "subsiding"}


def tab(bas, sat):
    return "\n".join(["| " + " | ".join(bas) + " |", "|" + "---|" * len(bas)] + ["| " + " | ".join(map(str, s)) + " |" for s in sat])


def main():
    m = ["# Supplementary Material: How much was eroded, but not when", "", "**Abstract**", "",
         "This file contains the criteria written before each test (S1), the constants of the model (S2), the earlier runs that informed the parameter ranges (S3), the 72 runs and their measures (S4), the repeated runs (S5), the continued runs (S6), "
         "the error of the rebuilt plateau (S7), further results of the test of form against lowering (S8) and the paired runs (S9). Values are rounded in the tables; all decisions were made on unrounded values.", ""]
    m += ["## S1. Criteria written beforehand", "",
          "*Volume.* Remnants inside 300 discs (radii 0.5, 1, 2 and 3 km, 75 each, random seed 1) are removed and the surface is rebuilt without them. Bias (median) and spread (root mean square) are described as functions of the distance to the nearest remaining plateau, "
          "with an exponential correlation. The error model is accepted if its 90% range contains the mean error of 80-97% of 100 other discs (seed 2). If not, the spread is scaled on the first 300 discs and tried once more on a third set of 100 (seed 3); this step was not needed. "
          "The reported range was to be the wider of the 5-95% range of 1,000 error surfaces (55-60 km³) and the range of the alternative constructions (56-65 km³). The paper gives both and their joint envelope, because the wider one excludes part of the other.", "",
          "*Form against lowering.* Conditions for making the test: a measure is used only if GLO-30 and the drone surfaces agree with r ≥ 0.8 in the training windows (slope 0.92, log relief 0.95); lowering from GLO-30 and from the drone surfaces must agree with r ≥ 0.9 and a median absolute difference ≤ 20 m (0.99 and 4.3 m). "
          "Verdicts: *transfers* if, for both slope and relief, the lower 95% limit of pooled skill is above 0 and at least two thirds of the map sheets with 100 or more windows have positive skill; *partly* if this holds for only one of the two, or if only the pooled condition holds for both; *does not transfer* otherwise.", "",
          "*Model runs.* Measures and bands: B1, ratio of mean lowering, 0.7-1.3; B2, difference in caprock share, ≤ 0.10 in absolute value; B3, Kolmogorov-Smirnov distance between the distributions of lowering, ≤ 0.15; B4, ratio of the median slope of ground lowered by 20 m or more, 0.7-1.3; B5, ratio of the median relief within 1 km, 0.7-1.3. "
          "Misfit is the mean of |ln B1|/ln 1.3, |B2|/0.10, B3/0.15, |ln B4|/ln 1.3 and |ln B5|/ln 1.3.", "",
          "Reproduction: at least one run passes 5/5 in the whole area and at least 4/5 in both halves. Transfer: the run with the lowest misfit in one half passes at least 4/5 in the other, in both directions; if not, but the lower 95% limit of the rank correlation between misfit in the two halves is above 0, a common ordering is reported. "
          "Date: not readable if the twin test does not exceed one third (Wilson 95% lower limit) or if the eight runs with the lowest misfit include all three dates; a candidate date only if the twin test succeeds and all eight share one date. "
          "Influence: marked if the partial rank correlation is at least 0.3 in absolute value and its 95% interval excludes 0. Subsiding basins: important if they change lowering in the south by at least 20% within the same date and the permutation test gives p < 0.05. "
          "Future: usable if, after 1 million years, the range divided by the median is at most 0.5 for both plateau area and further lowering. "
          "Validity: a run is invalid if it contains non-finite values, if the river outlet misses its prescribed level or if the floor of a subsiding basin ends more than 20 m (median) from its present level. Invalid runs are not replaced.", ""]
    m += ["## S2. Constants of the model", "",
          "Table: **Table S0.** Constants of Eq. (2) for each unit. *K* and *R* are the varied erodibility of the tuff and the ratio of the caprock to it, *e*, *W* and *F* the varied threshold, lowering rate of bare tuff and diffusivity factor. Erodibilities are multiplied by 0.949.", "",
          tab(["Unit", "Position", "Erodibility (per year)", "*e*", "Diffusivity (m²/yr)", "Lowering of bare rock (m/Myr)"],
              [["Kızılkaya ignimbrite", "0-22 m below the rebuilt plateau", "*R K*", "*e*", "0.001 *F*", "7.7"], ["Gördeles and Tahar ignimbrites", "22-45 m", "*R K*", "*e*", "0.01 *F*", "7.7"],
               ["Soft tuff", "45-277 m", "*K*", "0", "0.01 *F*", "*W*"], ["Lower unit", "below 277 m; also Quaternary and older sediments", "0.4 *K*", "0", "0.005 *F*", "50"],
               ["Lavas and basement", "as mapped", "2 × 10^−7^", "0", "0.001 *F*", "7.7"]]), "",
          "Where a more detailed map exists (Sayın, 2008), the units below the caprock follow it. Lavas exposed in valleys more than 30 m below the rebuilt plateau (69 km²) are taken to have been buried at the start. The rate of 7.7 m/Myr is close to the middle of the range measured on the plateau by Sarıkaya et al. (2015). "
          "In each step the order is: change of base level, routing of water, stream incision, diffusion, lowering of bare rock, collapse of caprock. Closed depressions are filled every 25 steps and drained through their lowest outlets at every step. The outlets of the closed basins have a fixed elevation. "
          "Where basins subside, the surface and all rock boundaries inside them move down together.", ""]
    # S3
    s2 = []
    a = pd.read_csv(os.path.join(A9, "olcu.csv"))
    for x in (a, *(pd.read_csv(os.path.join(A9, f"olcu_kesif{k}.csv")) for k in ("", "2"))):
        for _, r in x.iterrows():
            if any(q[0] == r.kosu for q in s2):
                continue
            s2.append([r.kosu, TAR[r.kosu[0]], {"R": "none", "V": "narrow grooves", "P": "grooves and roughness"}[r.kosu[1]], f(r.alcalma, 1), *[f(r[k]) for k in ("B1", "B2", "B3", "B4", "B5")], int(r.gecen)])
    m += ["## S3. Runs made before the ensemble", "",
          "The first six runs (GR to EV) used the rules of an earlier forward scenario without change: tuff erodibility 2 × 10^−6^, caprock 2 × 10^−7^ to 1 × 10^−6^ per year. Runs GVK1 to GVK7 made the caprock easier to incise, without (GVK1 to GVK3) or with (GVK4 to GVK7) a threshold. "
          "One more run repeated GVK4 on the improved present surface with the starting surface used in the ensemble (B1 1.11, 3/5 passed). The observed mean lowering is 70.2 m.", "",
          "Table: **Table S1.** Earlier runs. Start in million years ago; valley information in the starting surface; mean lowering in metres.", "", tab(["Run", "Start", "Valleys given", "Lowering", "B1", "B2", "B3", "B4", "B5", "Passed"], s2), ""]
    # S3
    o = pd.read_csv(os.path.join(A10, "sonuc", "olcu.csv"))
    o = o[(o.dt == 1000) & (o.bas == "P")].sort_values("uye")
    print("S2 satir", len(s2), "S3 satir", len(o), "gecersiz", o[~o.gecerli.astype(bool)].uye.tolist())
    m += ["## S4. The 72 runs", "",
          "Table: **Table S2.** Settings. *K* tuff erodibility (10^−6^ per year), *R* caprock / tuff erodibility, *e* threshold (m/Myr), *W* lowering rate of bare tuff (m/Myr), *β* limiting slope (degrees), *F* diffusivity factor.", "",
          tab(["Run", "Start (Ma)", "Basins", "*K*", "*R*", "*e*", "*W*", "*β*", "*F*"], [[r.uye[1:], TAR[r.tarih], OVA[r.ova], f(r.K_tuf * 1e6), f(r.oran_kapak), f(r.esik_kapak, 0), f(r.E_tuf, 0), f(r.yamac_esik, 1), f(r.yayinim_kat)] for _, r in o.iterrows()]), "",
          "Table: **Table S3.** Measures. W whole area, N north, S south; P number of measures passed, M misfit. The two runs marked invalid are not used.", "",
          tab(["Run", "B1 W", "B2 W", "B3 W", "B4 W", "B5 W", "P W", "M W", "B1 N", "P N", "M N", "B1 S", "P S", "M S"],
              [[r.uye[1:] + ("" if r.gecerli else " (invalid)"), *[f(r["butun_" + k]) for k in ("B1", "B2", "B3", "B4", "B5")], int(r.butun_gecen), f(r.butun_sapma), f(r.kuzey_B1), int(r.kuzey_gecen), f(r.kuzey_sapma), f(r.guney_B1), int(r.guney_gecen), f(r.guney_sapma)] for _, r in o.iterrows()]), ""]
    # S4
    g = pd.read_csv(os.path.join(A10, "sonuc", "saglamlik.csv"))
    ad = {"500": "time step 500 years", "R1": "no valley lines, seed 1", "R2": "no valley lines, seed 2"}
    m += ["## S5. Repeated runs", "", "Table: **Table S4.** The three best runs repeated.", "",
          tab(["Run", "Change", "B1 before", "B1 after", "Misfit before", "Misfit after", "Passed before", "Passed after"],
              [[r.uye[1:], ad[str(r.kosu)], f(r.B1), f(r.B1_yeni), f(r.sapma), f(r.sapma_yeni), int(r.gecen), int(r.gecen_yeni)] for _, r in g.iterrows()]), ""]
    # S5
    h = open(os.path.join(A10, "sonuc", "hukum_s5.txt"), encoding="utf-8").read().splitlines()
    sat = []
    for q in h:
        if "milyon yil" in q and "en az" in q:
            v = q.replace(",", " ").replace("|", " ").split()
            sat.append([v[0], "plateau area (km²)" if "kapak_km2" in q else "further lowering (m)", *[f(float(v[v.index(k) + i]), 1) for k, i in (("az", 1), ("ortanca", 1), ("cok", 1))], f(float(v[-1]))])
    m += ["## S6. Runs continued from the present surface", "", "Table: **Table S5.** The eight runs with the lowest misfit (49, 20, 60, 3, 33, 5, 41 and 58), with the Kızılırmak lowering its bed by 50 m/Myr and the closed basins fixed.", "",
          tab(["Time (Myr)", "Quantity", "Lowest", "Median", "Highest", "Range / median"], sat), ""]
    # S6
    z = open(os.path.join(A10, "hacim", "ozet.txt"), encoding="utf-8").read().splitlines()
    hx = open(os.path.join(A10, "esli", "hacim_ek.txt"), encoding="utf-8").read().splitlines()
    vad = [(re.search(r"yuzey (\d+) m", q).group(1), [f(float(k)) for k in re.findall(r"(?:butun|kuzey|guney) ([\d.]+)", q)]) for q in hx if "daha alcak" in q]
    i = next(k for k, q in enumerate(z) if "uzaklik m" in q)
    hs = [q.split() for q in z[i + 1:i + 8]]
    j = next(k for k, q in enumerate(z) if q.startswith("4."))
    AD = ["Surface used in the paper", "Linear interpolation of the residuals", "Inverse-distance interpolation of the residuals", "Highest cap point within 1 km", "Remnant if within 10 m of the first surface (used: 15 m)", "Remnant if within 25 m",
          "Cap points on Pliocene units only", "Lavas exposed in the valleys were never covered"]
    m += ["## S7. Error of the rebuilt plateau", "", "Table: **Table S6.** Predicted minus true level at hidden remnants (m).", "", tab(["Distance to remaining plateau (m)", "Discs", "Bias", "Spread"], [[q[0], q[1], f(float(q[2]) + 0., 1).replace("−0.0", "0.0"), q[3]] for q in hs]), "",
          "The correlation of the normalised errors is 0.56 exp(−h / 3,939 m), where h is distance.", "",
          "Table: **Table S7.** Removed volume with alternative constructions (km³).", "", tab(["Construction", "All", "North", "South"], [[AD[k], *z[j + 1 + k].split()[-3:]] for k in range(8)] + [[f"Original surface {a} m lower away from the remnants (0 at 0.5 km, full at 1.5 km)", *q] for a, q in vad]), ""]
    h1 = [re.match(r"H1 bolge (\d): denenen (\d+) disk, ogrenilen (\d+) disk .*?dusen ([\d.]+)", q) for q in hx]
    h1 = [q.groups() for q in h1 if q]
    m += ["Table: **Table S0.** Check with separated regions. The error model is learned only from discs whose centres are at least 4 km from every disc centre of the region tested.", "",
          tab(["Region", "Discs tested", "Discs learned from", "Share within the 90% range"], [[int(a) + 1, b, c, d_] for a, b, c, d_ in h1] + [["All", sum(int(q[1]) for q in h1), "", re.search(r"HAVUZ: ([\d.]+)", "\n".join(hx)).group(1)]]), ""]
    # S8
    s = pd.read_csv(os.path.join(A7, "sinama.csv"))
    ol = {"egim_med": "slope", "rolyef_l": "log relief", "hi": "hypsometric integral", "tepe_pay": "share of flat high ground", "taban_pay": "share of flat low ground"}
    q = s[(s.koord == "D2") & s.kume.isin(["ana", "karsi"])]
    st = [[ol[k]] + [f"{f(r.beceri)} [{f(r.alt95)}, {f(r.ust95)}]" for u in ("ana", "karsi") for _, r in q[(q.olcu == k) & (q.kume == u)].iterrows()] + [f(float(s[(s.kume == "ana") & (s.olcu == k) & (s.koord == t)].beceri.iloc[0])) for t in ("D_yerel", "kot")]
          + [f(float(s[(s.kume == "ana_tavan") & (s.olcu == k)].beceri.iloc[0]))] for k in ol]
    n = open(os.path.join(A7, "bolge_asinmis.txt"), encoding="utf-8").read().splitlines()
    B, YER, sb, kip = {"Damsa_guney": "Damsa valley", "Karlik": "Karlık", "Bati": "western part"}, {"egim_med": "slope", "rolyef_l": "log relief"}, [], ""
    for r in n[1:]:
        if r.startswith("butun"):
            kip = "all windows"
        elif r.startswith("yalniz"):
            kip = "eroded windows"
        elif r.startswith("  "):
            v = r.split()
            sb.append([kip, YER[v[0]], B[v[1]], "the other two" if "oteki" in r else " and ".join(B[k] for k in v[3].split("+")), v[v.index("n") + 1], (v[v.index("n") + 2] + " " + " ".join(v[v.index("n") + 3:])).replace("-", "−")])
    m += ["## S8. Further results of the test of form against lowering", "",
          "Table: **Table S8.** Skill in the new area for all measures, with 95% intervals. Comparison set: windows mainly on lava, basement or older sediments. Last three columns: ignimbrite windows with local relief or elevation in place of lowering, and the variance explained by a curve fitted within the new area (cross-validated in 2 km blocks). Only slope and log relief enter the verdict.", "",
          tab(["Measure", "Ignimbrite (4,763 windows)", "Comparison set (578 windows)", "Local relief", "Elevation", "Fitted within"], st), "",
          "Table: **Table S9.** Regions within the drone surveys predicted from each other.", "", tab(["Windows", "Measure", "Predicted", "Learned from", "n", "Skill"], sb), ""]
    kt, g15, ck = open(os.path.join(A10, "hakem", "kontrol.txt"), encoding="utf-8").read(), open(os.path.join(A7, "bicim_g15.txt"), encoding="utf-8").read(), []
    e_ = lambda x: x.replace("-", "−")
    for a, n_, b, c in re.findall(r"esik (\d+) m, n (\d+): egim (\S+ \[.*?\]) \| rolyef (\S+ \[.*?\])", kt):
        ck.append([f"Lowered by at least {a} m" + (" (as in the paper)" if a == "20" else ""), f"{int(n_):,}", e_(b), e_(c)])
    for a, b, c in re.findall(r"blok (\d km) .*?egim (\[.*?\]) \| rolyef (\[.*?\])", kt):
        ck.append([f"Bootstrap blocks of {a}", "4,763", "−0.42 " + e_(b), "−0.22 " + e_(c)])
    q = re.findall(r"F1 GEM-15 \+ IHA, U: \w+ n (\d+) beceri (\S+ \[.*?\])", g15)
    ck.append(["GEM-15 and drone surfaces, final plateau surface", f"{int(q[0][0]):,}", e_(q[0][1]), e_(q[1][1])])
    for a, b in (("GLO-30, E2 \\(protokoldeki\\)", "Within 1.5 km of a stream draining 50 km² or more"), ("GEM-15 \\+ IHA, U", "The same with the final surface")):
        q = re.findall(r"F3 " + a + r", ana vadiye <= 1,5 km: \w+ egitim \d+, sinama (\d+): (\S+ \[.*?\])", g15)
        ck.append([b, f"{int(q[0][0]):,}", e_(q[0][1]), e_(q[1][1])])
    m += ["Table: **Table S0.** Skill in the new area under other choices, with 95% intervals.", "", tab(["Choice", "Windows", "Slope", "Relief"], ck), ""]
    esli = os.path.join(A10, "esli", "hukum.txt")
    if os.path.exists(esli):
        from m2b_esli import bolum
        m += bolum(tab, f)
    no = iter(range(1, 99))
    m = re.sub(r"(Table: \*\*Table S)\d+", lambda q: q.group(1) + str(next(no)), "\n".join(m))
    open(CIK, "w", encoding="utf-8", newline="\n").write(m)
    print(re.findall(r"\*\*(Table S\d+\.)\*\* ([^.]*)", m))
    print("yazildi", CIK)


if __name__ == "__main__":
    main()
