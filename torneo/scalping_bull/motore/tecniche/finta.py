# -*- coding: utf-8 -*-
"""La finta: salita pulita, una candela buca la EMA 10 con l'ombra e richiude sopra. Versione prudente (candele chiuse): si entra sopra il massimo di
quella candela, stop sul suo minimo, fuori se una candela chiude oltre la EMA 10. Regole in tecniche/finta.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale
from tecniche._attrezzi import corsa, visto

NOME, TF = "La finta", ["5m", "1m"]
PARAMETRI = {"pulite": 10, "lontana": 2.0, "profonda": 1.0, "attesa": 2, "lati": (LONG, SHORT)}


def cerca(g, p=PARAMETRI, tecnica="finta"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        e5, e10, e60, e223 = media(5), media(10), media(60), media(223)
        ok = (e5 > e10) & (e10 > e60) & (e60 > e223) & ((e10 / e60 - 1) * 100 >= p["lontana"])
        ok &= (o > e10) & (l < e10) & (c > e10) & ((1 - l / e10) * 100 <= p["profonda"])
        ok[1:] &= corsa(c > e10)[:-1] >= p["pulite"]
        ok[:230] = False
        for i in np.flatnonzero(ok):
            segnali.append(Segnale(tecnica, lato, int(i), v(h[i]), valido=p["attesa"], annulla_chiusura=v(e10[i]), stop=v(l[i] * 0.9995), segui=10,
                                   forma={"prima": int(i), "livello": v(h[i])}))
    return segnali
