# -*- coding: utf-8 -*-
"""Ombra sulla media: dopo tanto tempo dalla stessa parte, l'ombra di una candela tocca la EMA 60 o la 223 e la chiusura la respinge; la candela
dopo conferma col colore. Stop oltre l'ombra. Regole in tecniche/ombra-sulla-media.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale
from tecniche._attrezzi import corsa, visto

NOME, TF = "Ombra sulla media", ["5m"]
PARAMETRI = {"lontano": 20, "tolleranza": 0.15, "ombra": 1.0, "rischi": 2.0, "medie": (223, 60), "lati": (LONG, SHORT)}


def cerca(g, p=PARAMETRI, tecnica="ombra-sulla-media"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        corpo = np.abs(c - o)
        for m in p["medie"]:
            M = media(m)
            lontano = corsa(l > M * (1 + p["tolleranza"] / 100))
            A = (l <= M * (1 + p["tolleranza"] / 100)) & (c > M) & (np.minimum(o, c) - l >= p["ombra"] * corpo)
            A[1:] &= lontano[:-1] >= p["lontano"]
            for k in np.flatnonzero(A[:-1] & (c > o)[1:] & (c > M)[1:]):
                i = k + 1
                if i < 230:
                    continue
                stop, fine = l[k] * 0.9995, (media(60)[i] if m == 223 and media(60)[i] > c[i] * 1.002 else None)
                bersaglio = fine if fine else c[i] + p["rischi"] * (c[i] - stop)
                segnali.append(Segnale(tecnica, lato, int(i), v(c[i]), ordine="mercato", valido=1, stop=v(stop), bersaglio=v(bersaglio), voto=float(m == 223),
                                       forma={"prima": int(k), "livello": v(l[k]), "media": m}))
    return segnali
