# -*- coding: utf-8 -*-
"""Bud nel Bud: dentro un Bud ancora in attesa (massimo G) se ne forma uno piu' basso (massimo P): si entra su P, primo traguardo G.
Regole in tecniche/bud-nel-bud.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale
from tecniche._attrezzi import bud, visto

NOME, TF = "Bud nel Bud", ["5m", "30m"]
PARAMETRI = {"riposo": 2, "distanza_max": 5.0, "distanza_min": 0.3, "attesa": 100, "lati": (LONG, SHORT)}


def cerca(g, p=PARAMETRI, tecnica="bud-nel-bud"):
    p = {**PARAMETRI, **p}
    segnali, R = [], p["riposo"]
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        # P: massimo piu' alto della candela prima e non superato nelle R candele dopo
        P = np.zeros(g.n, bool)
        P[1:] = h[1:] > h[:-1]
        for r in range(1, R + 1):
            P[:-r] &= h[r:] <= h[:-r]
            P[-r:] = False
        dove, visti = np.flatnonzero(P), set()
        for s in bud(g, riposo=R, lati=(lato,)):
            k = s.forma["prima"]
            G, fondo = h[k], l[k]
            for q in dove[np.searchsorted(dove, k + R + 1):]:
                if q > k + p["attesa"] or (h[k + 1:q + R + 1] > G).any() or (c[k + 1:q + R + 1] < fondo).any():
                    break
                d = (G / h[q] - 1) * 100
                if q in visti or not p["distanza_min"] <= d <= p["distanza_max"]:
                    continue
                visti.add(q)
                segnali.append(Segnale(tecnica, lato, int(q + R), v(h[q]), valido=int(k + p["attesa"] - q), annulla_chiusura=v(fondo), arrivo_max=3.0, rientro=v(h[q]),
                                       bersaglio=v(G), voto=float(d), forma={"prima": int(q), "livello": v(h[q]), "grande": int(k)}))
    return segnali
