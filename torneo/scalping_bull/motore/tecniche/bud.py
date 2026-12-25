# -*- coding: utf-8 -*-
"""Bud (Bud Spencer): una candela rompe la EMA 10 e segna un massimo, almeno due candele riposano senza superarlo,
si entra quando il prezzo lo supera. Al contrario per lo short. Regole dal video Q0eBGgEQydw (12/05/2026).

`riposo` = 2 e' il Bud classico, 4 il «Bud to the moon».
"""
import numpy as np

from nucleo import LONG, SHORT, Segnale

NOME, TF = "Bud", ["5m", "30m"]
PARAMETRI = {
    "riposo": 2,        # detto [2:35]
    "attesa": 100,      # detto: puo' aspettare anche 100 candele [10:11-11:01]
    "arrivo_max": 3.0,  # detto: candela scartata oltre il 3% a 5 minuti [26:47-29:43]
    "lati": (LONG, SHORT),
}


def primo_oltre(x):
    """Per ogni candela, la prima successiva con un valore piu' alto (n se non c'e')."""
    n = len(x)
    fuori, pila = np.full(n, n), []
    for i, v in enumerate(x.tolist()):
        while pila and pila[-1][1] < v:
            fuori[pila.pop()[0]] = i
        pila.append((i, v))
    return fuori


def cerca(g, p=PARAMETRI, tecnica="bud"):
    p = {**PARAMETRI, **p}
    e10, medie = g.ema(10), (g.ema(60), g.ema(223))
    segnali = []
    for lato in p["lati"]:
        su, giu = (g.h, g.l) if lato == LONG else (-g.l, -g.h)
        o, c, m = lato * g.o, lato * g.c, lato * e10
        dopo = primo_oltre(su)
        # la candela parte da sotto la media (o la chiusura prima era sotto) e la supera, anche solo con l'ombra
        rompe = np.zeros(g.n, bool)
        rompe[1:] = (np.minimum(o[1:], c[:-1]) < m[:-1]) & (su[1:] > m[1:])
        for k in np.flatnonzero(rompe & (dopo - np.arange(g.n) > p["riposo"])):
            i = k + p["riposo"]
            if k < 230 or i >= g.n:
                continue
            # annullato se nel riposo una candela ha gia' chiuso sotto il minimo di quella del Bud
            if (c[k + 1:i + 1] < giu[k]).any():
                continue
            livello = float(lato * su[k])
            sopra = [float(x[i]) for x in medie if (x[i] - livello) * lato > 0.001 * livello]
            lungo = float(g.h[k] - g.l[k])
            bersaglio = min(sopra, key=lambda x: abs(x - livello)) if sopra else livello + lato * lungo
            segnali.append(Segnale(tecnica, lato, int(i), livello, valido=p["attesa"], annulla_chiusura=float(lato * giu[k]), arrivo_max=p["arrivo_max"],
                                   rientro=livello, bersaglio=bersaglio, forma={"prima": int(k), "livello": livello}))
    return segnali
