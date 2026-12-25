# -*- coding: utf-8 -*-
"""Le tre cime: tre massimi sempre piu' bassi con i minimi che salgono, sopra la EMA 60: si entra quando il prezzo supera la terza cima.
Regole in tecniche/tre-cime.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale
from tecniche._attrezzi import visto

NOME, TF = "Le tre cime", ["5m", "30m"]
PARAMETRI = {"mezza": 3, "durata": 80, "attesa": 30, "oltre": 1.5, "lati": (LONG, SHORT)}


def cime(x, m):
    from numpy.lib.stride_tricks import sliding_window_view as w
    f = w(x, 2 * m + 1)
    return np.flatnonzero((f[:, m] == f.max(1)) & (f[:, m] > f[:, m - 1]) & (f[:, m] > f[:, m + 1])) + m


def cerca(g, p=PARAMETRI, tecnica="tre-cime"):
    p = {**PARAMETRI, **p}
    segnali, m = [], p["mezza"]
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        e60, C = media(60), cime(h, m)
        for a, b, d in zip(C, C[1:], C[2:]):
            i = int(d + m)
            if a < 230 or i >= g.n or d - a > p["durata"] or not h[a] > h[b] > h[d]:
                continue
            m1, m2 = l[a:b + 1].min(), l[b:d + 1].min()
            if m1 >= m2 or c[i] <= e60[i] or l[d:i + 1].min() < m2:
                continue
            segnali.append(Segnale(tecnica, lato, i, v(h[d]), valido=p["attesa"], annulla=v(m2), arrivo_max=3.0, rientro=v(h[d]), bersaglio=v(h[a] * (1 + p["oltre"] / 100)),
                                   voto=float((h[a] / h[d] - 1) * 100), forma={"prima": int(d), "tocchi": [int(a), int(b), int(d)], "livello": v(h[d])}))
    return segnali
