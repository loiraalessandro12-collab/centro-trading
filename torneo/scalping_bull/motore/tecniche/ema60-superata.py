# -*- coding: utf-8 -*-
"""EMA 60 superata: la seconda volta che il prezzo arriva da sotto alla EMA 60, senza nuovi minimi in mezzo, la supera con la chiusura:
da soffitto diventa pavimento. Fuori se una candela richiude sotto. Regole in tecniche/ema60-superata.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import visto

NOME, TF = "EMA 60 superata", ["30m"]
PARAMETRI = {"volta": 2, "fra": 48, "distacco": 1.0, "tolleranza": 0.3, "sotto": 24, "segui": 60, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="ema60-superata"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        M = media(60)
        tocchi, minimo, prima, sotto = [], np.inf, np.inf, 0      # tocchi da sotto, minimo dopo l'ultimo tocco, minimo prima del primo
        for i in range(230, g.n):
            if c[i] > M[i]:
                if len(tocchi) >= p["volta"] - 1 and sotto >= p["sotto"] and minimo <= M[i] * (1 - p["distacco"] / 100):
                    segnali.append(Segnale(tecnica, lato, i, v(c[i]), ordine="mercato", valido=1, segui=p["segui"], voto=float(len(tocchi) + 1),
                                           forma={"prima": int(tocchi[0]), "tocchi": [int(x) for x in tocchi], "livello": v(M[i])}))
                tocchi, minimo, prima, sotto = [], np.inf, np.inf, 0
                continue
            sotto += 1
            if tocchi and (i - tocchi[-1] > p["fra"] or l[i] < prima):
                tocchi, prima, minimo = [], min(prima, l[i]), np.inf
            if h[i] >= M[i] * (1 - p["tolleranza"] / 100):
                if tocchi and minimo > M[i] * (1 - p["distacco"] / 100):
                    tocchi[-1] = i
                else:
                    tocchi.append(i)
                minimo = np.inf
            elif tocchi:
                minimo = min(minimo, l[i])
            else:
                prima = min(prima, l[i])
    return segnali
