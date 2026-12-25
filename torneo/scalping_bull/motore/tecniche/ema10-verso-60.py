# -*- coding: utf-8 -*-
"""EMA 10 persa, si va alla 60: dopo una salita forte tutta sopra la EMA 10, con almeno due prove dello stesso minimo, il prezzo chiude sotto:
short con obiettivo la EMA 60. Regole in tecniche/ema10-verso-60.json."""
import numpy as np

from nucleo import SHORT, Segnale
from tecniche._attrezzi import corsa, ultimi, visto

NOME, TF = "EMA 10 persa, si va alla 60", ["30m"]
PARAMETRI = {"sopra": 10, "prove": 2, "tolleranza": 0.15, "salita": 10.0, "spazio": 2.0, "guardo": 48, "lati": (SHORT,)}


def cerca(g, p=PARAMETRI, tecnica="ema10-verso-60"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, -lato)                 # si guarda la salita (per lo short) o la discesa capovolta (per il long)
        e10, e60 = media(10), media(60)
        sopra, cima = corsa(c >= e10), ultimi(h, p["guardo"], np.max)
        for i in np.flatnonzero((c < e10)[1:] & (sopra[:-1] >= p["sopra"])) + 1:
            if i < 230 or (cima[i] / e60[i] - 1) * 100 < p["salita"] or (c[i] / e60[i] - 1) * 100 < p["spazio"]:
                continue
            da = i - sopra[i - 1]
            ombre = [l[k] for k in range(da, i) if l[k] < e10[k] <= c[k]]
            if len(ombre) < p["prove"]:
                continue
            L = min(ombre)
            if sum(x <= L * (1 + p["tolleranza"] / 100) for x in ombre) < p["prove"] or c[i] >= L:
                continue
            segnali.append(Segnale(tecnica, lato, int(i), v(c[i]), ordine="mercato", valido=1, segui=10, verso=60, bersaglio=v(e60[i]), voto=float(len(ombre)),
                                   forma={"prima": int(da), "livello": v(L)}))
    return segnali
