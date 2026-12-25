# -*- coding: utf-8 -*-
"""Maxi Bud: il massimo del Bud e' anche il massimo di giornata e poco sopra c'e' un secondo livello (massimo di ieri, dei 5 giorni o una media lenta):
si aspetta quello. Regole in tecniche/maxi-bud.json."""
import dataclasses

import numpy as np

from nucleo import LONG
from tecniche._attrezzi import bud, visto

NOME, TF = "Maxi Bud", ["5m", "30m"]
PARAMETRI = {"secondo": 2.0, "minimo": 0.2, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="maxi-bud"):
    p = {**PARAMETRI, **p}
    segnali, gg = [], g.giorno
    inizi = np.flatnonzero(np.concatenate([[True], gg[1:] != gg[:-1]]))
    quale = np.searchsorted(inizi, np.arange(g.n), "right") - 1
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        massimi = np.maximum.reduceat(h, inizi)
        lente = (media(60), media(223))
        for s in bud(g, riposo=2, lati=(lato,)):
            d, i = quale[s.i], s.i
            L = h[s.forma["prima"]]
            if d < 5 or h[inizi[d]:i + 1].max() > L:
                continue
            sopra = [x for x in (massimi[d - 1], massimi[d - 5:d].max(), *(m[i] for m in lente)) if p["minimo"] <= (x / L - 1) * 100 <= p["secondo"]]
            if sopra:
                segnali.append(dataclasses.replace(s, tecnica=tecnica, bersaglio=v(min(sopra)), arrivo_max=float("inf"), forma={**s.forma, "secondo": v(min(sopra))}))
    return segnali
