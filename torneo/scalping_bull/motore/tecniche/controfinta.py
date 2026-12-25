# -*- coding: utf-8 -*-
"""Controfinta: il Bud viene superato e la candela richiude sotto (finta). La riga si sposta sul massimo della finta: si entra se viene superato quello.
Regole in tecniche/controfinta.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale
from tecniche._attrezzi import bud, prima_media, visto

NOME, TF = "Controfinta", ["5m", "30m"]
PARAMETRI = {"candele_finta": 2, "scadenza": 50, "lati": (LONG, SHORT)}


def finte(g, lato, quante=2):
    """(k candela del Bud, j rottura, e chiusura sotto il livello, F massimo della finta), nella scala «vista» dal lato."""
    chiave = ("finte", lato, quante)
    if chiave not in g._memo:
        h, l, c, o, media, v = visto(g, lato)
        fuori, viste = [], set()
        for s in bud(g, riposo=2, lati=(lato,)):
            k = s.forma["prima"]
            L, fondo, fine = h[k], l[k], min(s.i + 1 + s.valido, g.n)
            pezzo = np.flatnonzero((h[s.i + 1:fine] > L) | (c[s.i + 1:fine] < fondo))
            if not len(pezzo):
                continue
            j = s.i + 1 + int(pezzo[0])
            if h[j] <= L or j in viste:
                continue
            for e in range(j, min(j + quante, g.n)):
                if c[e] < L:
                    viste.add(j)
                    fuori.append((k, j, e, float(h[j:e + 1].max())))
                    break
        g._memo[chiave] = fuori
    return g._memo[chiave]


def cerca(g, p=PARAMETRI, tecnica="controfinta"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        lente = (media(60), media(223))
        for k, j, e, F in finte(g, lato, p["candele_finta"]):
            if c[e] < l[k]:
                continue
            b = prima_media(lente, e, F) or F * h[k] / l[k]
            segnali.append(Segnale(tecnica, lato, int(e), v(F), valido=p["scadenza"], annulla_chiusura=v(l[k]), arrivo_max=3.0, rientro=v(F), bersaglio=v(b),
                                   forma={"prima": int(j), "livello": v(F), "bud": int(k), "vecchio": v(h[k])}))
    return segnali
