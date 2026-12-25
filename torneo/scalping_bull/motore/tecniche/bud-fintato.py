# -*- coding: utf-8 -*-
"""Bud fintato: la rottura del Bud fallisce e la candela richiude sotto il livello: si va dalla parte opposta, stop sopra il massimo della finta.
Regole in tecniche/bud-fintato.json."""
from nucleo import LONG, SHORT, Segnale
from tecniche._attrezzi import visto
from tecniche.controfinta import finte

NOME, TF = "Bud fintato", ["5m", "30m"]
PARAMETRI = {"candele_finta": 2, "enorme": 3.0, "spazio": 1.0, "lati": (LONG, SHORT)}


def cerca(g, p=PARAMETRI, tecnica="bud-fintato"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:                                      # `lato` e' quello del Bud che fallisce: l'operazione e' l'opposta
        h, l, c, o, media, v = visto(g, lato)
        medie = (media(10), media(60), media(223))
        for k, j, e, F in finte(g, lato, p["candele_finta"]):
            if (h[j] / o[j] - 1) * 100 > p["enorme"]:           # arrivata con una candela enorme: serve un'altra chiusura piu' bassa
                e += 1
                if e >= g.n or c[e] >= c[e - 1] or h[e] > F:
                    continue
            sotto = [float(m[e]) for m in medie if (c[e] / m[e] - 1) * 100 >= p["spazio"]]
            if not sotto:
                continue
            segnali.append(Segnale(tecnica, -lato, int(e), v(c[e]), ordine="mercato", valido=1, stop=v(F * 1.0005), bersaglio=v(max(sotto)),
                                   forma={"prima": int(j), "livello": v(h[k]), "bud": int(k)}))
    return segnali
