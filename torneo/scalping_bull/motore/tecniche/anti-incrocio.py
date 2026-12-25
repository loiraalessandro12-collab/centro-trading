# -*- coding: utf-8 -*-
"""Anti-incrocio: dopo una forte salita la EMA 60 scende verso la 223 come per tagliarla, ma il prezzo riposa e riparte prima
del taglio. Si entra con un Bud (almeno due candele di riposo). Regole in tecniche/anti-incrocio.json."""
import importlib.util
from pathlib import Path

import numpy as np

from nucleo import LONG

NOME, TF = "Anti-incrocio", ["5m", "30m"]
PARAMETRI = {
    "riposo": 2,       # detto (due o tre)
    "sopra_da": 60,    # candele con la 60 sopra la 223, scelto da noi
    "salita": 3.0,     # % scelta da noi (dice solo «forte»)
    "distanza": 1.0,   # % massima fra le due medie, vista negli esempi (0,3 e 0,9)
    "lati": (LONG,),
}
_s = importlib.util.spec_from_file_location("figura_bud", Path(__file__).with_name("bud.py"))
_bud = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_bud)


def corsa(x):
    n = np.arange(1, len(x) + 1)
    return n - np.maximum.accumulate(np.where(x, 0, n))


def cerca(g, p=PARAMETRI, tecnica="anti-incrocio"):
    p = {**PARAMETRI, **p}
    a, b = g.ema(60), g.ema(223)
    fuori, corse = [], {L: corsa((a - b) * L > 0) for L in p["lati"]}
    for s in _bud.cerca(g, {"riposo": p["riposo"], "lati": p["lati"], "attesa": 30, "arrivo_max": 3.0}, tecnica):
        i, L = s.i, s.lato
        div = (a - b) * L
        n = corse[L][i]
        if n < p["sopra_da"]:
            continue
        d = div[i] / g.c[i] * 100
        if not 0 < d < p["distanza"] or div[i] >= div[i - 5]:
            continue
        da = i - min(n, 300)
        if L == LONG:
            cima = da + int(np.argmax(g.h[da:i + 1]))
            forte = (g.h[cima] / g.l[max(0, da - 60):cima + 1].min() - 1) * 100
            bucata = (g.c[cima:i + 1] < b[cima:i + 1]).any()
            fondo = g.l[s.forma["prima"]:i + 1].min()
        else:
            cima = da + int(np.argmin(g.l[da:i + 1]))
            forte = (g.h[max(0, da - 60):cima + 1].max() / g.l[cima] - 1) * 100
            bucata = (g.c[cima:i + 1] > b[cima:i + 1]).any()
            fondo = g.h[s.forma["prima"]:i + 1].max()
        if forte < p["salita"] or not bucata:
            continue
        s.stop, s.rientro, s.bersaglio, s.segui, s.poi_segui = float(fondo), float("nan"), float("nan"), 223 if (s.livello - b[i]) * L > 0 else 0, 60
        fuori.append(s)
    return fuori
