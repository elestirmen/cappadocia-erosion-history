"""Check that the package gives the published results.  python check_package.py [tables | run]
tables: verdicts of the two model experiments are recomputed from the stored measures and compared with the stored text files (about a minute)
run:    the first 200,000 years of run U20 are repeated from the input rasters and compared with its stored log (needs prepare_inputs.py first)"""
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

from ortak import BURASI, KOK


def tables():
    with tempfile.TemporaryDirectory() as t:                       # the stored results stay untouched
        shutil.copytree(os.path.join(KOK, "asama10"), os.path.join(t, "asama10"))
        for kod, dosya in (("a10d_olcu.py", ("sonuc", "hukum.txt")), ("a10g_esli_hukum.py", ("esli", "hukum.txt"))):
            yol = os.path.join(t, "asama10", *dosya)
            eski = open(yol, encoding="utf-8").read()
            os.remove(yol)
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(BURASI, kod), "hukum"], env=dict(os.environ, YUZEY_EVRIMI_KOK=t), capture_output=True, text=True, encoding="utf-8")
            if r.returncode:
                print(kod, "FAILED\n", r.stderr[-1500:])
                continue
            yeni = open(yol, encoding="utf-8").read()
            print("/".join(dosya), "identical" if yeni == eski else "DIFFERENT")
            if yeni != eski:
                for a, b in zip(eski.splitlines(), yeni.splitlines()):
                    if a != b:
                        print("  stored:", a, "\n  new   :", b)


def run():
    from a10b_kume import Kosu, uyeler
    q, e = Kosu(uyeler()["U20"]), pd.read_csv(os.path.join(KOK, "asama10", "kume", "U20", "kosu.csv")).set_index("once")
    for k in (q.K - 1, q.K - 2):
        q.yuzbin(k)
        a = round(float((q.S0 - q.md.kare())[q.gv].mean()), 2)
        print(f"{k / 10} million years ago: mean lowering {a} m, stored {e.alcalma_guven[k / 10]} m", "identical" if a == e.alcalma_guven[k / 10] else "DIFFERENT")


if __name__ == "__main__":
    (run if sys.argv[1:] == ["run"] else tables)()
