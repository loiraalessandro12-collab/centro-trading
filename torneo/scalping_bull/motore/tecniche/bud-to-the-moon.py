# -*- coding: utf-8 -*-
"""Bud to the moon: un Bud con almeno quattro candele di riposo sotto il massimo. Regole in tecniche/bud-to-the-moon.json."""
import dataclasses

from nucleo import LONG
from tecniche._attrezzi import bud

NOME, TF = "Bud to the moon", ["5m", "30m"]
PARAMETRI = {"riposo": 4, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="bud-to-the-moon"):
    p = {**PARAMETRI, **p}
    return [dataclasses.replace(s, tecnica=tecnica) for s in bud(g, riposo=p["riposo"], lati=p["lati"])]
