# -*- coding: utf-8 -*-
"""Molla: nel cambio Shimano (prezzo fra la EMA 223 e la 60) il prezzo si comprime, appoggiato alla EMA 10 che sale, contro la EMA 60: si entra quando
la supera. Regole in tecniche/molla.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import corsa, ultimi, visto

NOME, TF = "Molla", ["5m"]
PARAMETRI = {"riposo": 5, "dentro": 15, "vicino": 0.2, "sotto10": 0.05, "attesa": 5, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="molla"):
    p = {**PARAMETRI, **p}
    segnali, n = [], p["riposo"]
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        a, b, e10 = media(60), media(223), media(10)
        L = ultimi(h, n, np.max)
        ok = (corsa((c < a) & (c > b) & (a > b)) >= p["dentro"]) & (corsa(c >= e10 * (1 - p["sotto10"] / 100)) >= n) & (e10 > b) & (e10 < a)
        ok[n:] &= e10[n:] > e10[:-n]
        ok &= np.abs(L / a - 1) * 100 <= p["vicino"]
        ok[:230] = False
        prima = None
        for i in np.flatnonzero(ok):
            if prima is not None and i - prima[0] <= p["attesa"] and L[i] == prima[1]:
                continue
            prima = (i, L[i])
            segnali.append(Segnale(tecnica, lato, int(i), v(L[i]), valido=p["attesa"], annulla_chiusura=v(b[i]), arrivo_max=3.0, rientro=v(L[i]),
                                   bersaglio=v(L[i] * (1 + (a[i] - b[i]) / a[i])), forma={"prima": int(i - n + 1), "livello": v(L[i])}))
    return segnali
