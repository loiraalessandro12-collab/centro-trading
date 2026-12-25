# -*- coding: utf-8 -*-
"""Dalla EMA 60 alla 223: il prezzo stava sopra la EMA 60 da tempo e ci chiude sotto; se la 223 e' piu' in basso, e' lei il traguardo.
Ingresso e stop sono scelti da noi: lui non li dice. Regole in tecniche/ema223-bersaglio.json."""
import numpy as np

from nucleo import SHORT, Segnale
from tecniche._attrezzi import corsa, visto

NOME, TF = "Dalla EMA 60 alla 223", ["5m"]
PARAMETRI = {"sopra": 20, "spazio": 1.0, "lati": (SHORT,)}


def cerca(g, p=PARAMETRI, tecnica="ema223-bersaglio"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, -lato)
        a, b = media(60), media(223)
        n = corsa(c >= a)
        ok = (c < a) & (a > b) & ((c / b - 1) * 100 >= p["spazio"])
        ok[1:] &= n[:-1] >= p["sopra"]
        ok[:230] = False
        for i in np.flatnonzero(ok):
            segnali.append(Segnale(tecnica, lato, int(i), v(c[i]), ordine="mercato", valido=1, segui=60, verso=223, bersaglio=v(b[i]), voto=float(n[i - 1]), forma={"prima": int(i), "livello": v(a[i])}))
    return segnali
