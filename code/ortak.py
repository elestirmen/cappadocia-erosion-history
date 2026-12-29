# -*- coding: utf-8 -*-
"""Shared paths. The data folder of this repository is used unless YUZEY_EVRIMI_KOK points somewhere else.
KAYA_VERI (full-resolution drone mosaics) is not distributed; only scripts a1a and a1c need it."""
import os

BURASI = os.path.dirname(os.path.abspath(__file__))
KOK = os.environ.get("YUZEY_EVRIMI_KOK", os.path.normpath(os.path.join(BURASI, "..", "data")))
PILOT = os.path.join(KOK, "pilot_20261204")
ASAMA0 = os.path.join(KOK, "asama0")
KAYA_VERI = os.environ.get("KAYA_VERI", os.path.join(KOK, "drone"))
KAYA_KOK = os.path.dirname(KAYA_VERI)
