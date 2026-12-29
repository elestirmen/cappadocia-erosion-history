r"""Asama 7e: komsu vadi sinamasinin yalniz asinmis pencerelerle (D2 >= 20 m) yinelenmesi; 27 Aralik 2026, makale icin.
a7b'deki yontem denetimi plato pencerelerini de iceriyordu, yeni alan sinamasi icermiyordu: ikisi ayni kosulda karsilastirilsin diye eklendi (hukmu degistirmez).
Kullanim: python a7e_bolge_asinmis.py > asama7/bolge_asinmis.txt"""
import os
import numpy as np
import pandas as pd

import a7b_sinama as a
t=pd.read_csv(os.path.join(a.A7,"pencere.csv"),low_memory=False)
an=(t.gecerli_iha==1)&(t.guven_bilinen>=.5)&t.D2_iha.notna()&(t.guven>=.5)
q=t[an]
print(q.bolge_iha.value_counts().to_dict(), "asinmis", q[q.D2>=20].bolge_iha.value_counts().to_dict())
for ad,k in (("butun pencereler (yayindaki)",q),("yalniz asinmis D2>=20",q[q.D2>=20])):
    print(ad)
    for y in ("egim_med","rolyef_l"):
        for b,egt in (("Damsa_guney",None),("Karlik",None),("Bati",None),("Damsa_guney",["Karlik"]),("Karlik",["Damsa_guney"]),("Bati",["Damsa_guney","Karlik"])):
            e=k[k.bolge_iha.isin(egt)] if egt else k[k.bolge_iha!=b]
            x=k[k.bolge_iha==b].reset_index(drop=True)
            s=a.beceri(x,y,a.tahmin(e,x,y,"D2"),e[y].mean())
            r=a.boot(s,np.random.default_rng(1))
            print(f"  {y:9s} {b:12s} egitim {'+'.join(egt) if egt else 'oteki ikisi':22s} n {len(x):4d} {1-s.m.sum()/s.o.sum():+.2f} [{np.percentile(r,2.5):+.2f}, {np.percentile(r,97.5):+.2f}]")
# yeni alan
eg=t[t.egitim]; s=t[t.uzak&(t.kume=="ana")]
for ad,x,e,tb in (("yeni alan asinmis",s[s.D2>=20],eg,eg[eg.D2>=20]),("yeni alan plato dahil, protokol tabani (asinmis ort)",s,eg,eg[eg.D2>=20]),("yeni alan plato dahil, taban butun egitim ort",s,eg,eg)):
    for y in ("egim_med","rolyef_l"):
        x=x.reset_index(drop=True)
        z=a.beceri(x,y,a.tahmin(e,x,y,"D2"),tb[y].mean()); r=a.boot(z,np.random.default_rng(1))
        print(f"{ad:55s} {y:9s} n {len(x)} {1-z.m.sum()/z.o.sum():+.2f} [{np.percentile(r,2.5):+.2f}, {np.percentile(r,97.5):+.2f}]")
