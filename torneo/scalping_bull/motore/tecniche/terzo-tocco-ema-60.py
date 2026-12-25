# -*- coding: utf-8 -*-
"""Terzo tocco sulla EMA 60: da sotto il prezzo la tocca almeno tre volte; si entra sopra il piu' alto dei tocchi, con obiettivo la EMA 223.
Regole in tecniche/terzo-tocco-ema-60.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import visto

NOME, TF = "Terzo tocco sulla EMA 60", ["5m", "30m"]
# finestra 100: la sua soglia nell'indicatore (3s9RHHWgNbA 46:16); le altre misure sono scelte da noi
PARAMETRI = {"tocchi": 3, "tolleranza": 0.15, "distanza": 3, "finestra": 100, "attesa": 12, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="terzo-tocco-ema-60"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        M, lenta = media(60), media(223)
        tocca = h >= M * (1 - p["tolleranza"] / 100)
        tocca[1:] &= c[:-1] < M[:-1]
        gruppi = []                                             # un tocco = candele vicine fra loro meno di `distanza`
        for i in np.flatnonzero(tocca):
            if i < 230:
                continue
            if gruppi and i - gruppi[-1][-1] < p["distanza"]:
                gruppi[-1].append(i)
                continue
            gruppi.append([i])
            vicini = [q for q in gruppi[-34:] if q[0] > i - p["finestra"]]
            if len(vicini) < p["tocchi"] or c[i] > M[i]:
                continue
            L = max(h[q].max() for q in vicini)
            if L <= M[i] or lenta[i] <= L * 1.002:
                continue
            segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=p["attesa"], arrivo_max=3.0, segui=60, verso=223, bersaglio=v(lenta[i]), voto=float(len(vicini)),
                                   forma={"prima": int(i), "tocchi": [int(q[0]) for q in vicini], "livello": v(L)}))
    return segnali
