# -*- coding: utf-8 -*-
"""Terzo tocco plus: come il terzo tocco, ma il livello e' il massimo (o il minimo) di IERI, gia' provato almeno due volte.
Una candela che chiude oltre lo consuma; un'ombra oltre lo sposta. Regole in tecniche/terzo-tocco-plus.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale

NOME, TF = "Terzo tocco plus", ["30m"]
PARAMETRI = {
    "tolleranza": 0.5,   # % scelta da noi (SOL 0,5, ALLO 0,6, POWER circa 1,5)
    "distacco": 0.5,     # % di ritorno fra un tocco e l'altro, scelta da noi (detta solo la candela rossa)
    "bersaglio": 2.0,    # % scelta da noi: valore tipico visto
    "durata": 1,         # detto: si esce comunque alla chiusura della candela da 30 minuti che ha rotto
    "arrivo_max": 3.0,
    "lati": (LONG, SHORT),
}


def cerca(g, p=PARAMETRI, tecnica="terzo-tocco-plus"):
    p = {**PARAMETRI, **p}
    toll, dist = p["tolleranza"] / 100, p["distacco"] / 100
    gg = g.giorno
    inizi = np.flatnonzero(np.concatenate([[True], gg[1:] != gg[:-1]]))
    fini = np.concatenate([inizi[1:], [g.n]])
    segnali = []
    for lato in p["lati"]:
        h, l, c, o = (g.h, g.l, g.c, g.o) if lato == LONG else (1 / g.l, 1 / g.h, 1 / g.c, 1 / g.o)
        for d in range(1, len(inizi)):
            a, b, z = inizi[d - 1], inizi[d], fini[d]
            if b - a < 40 or b < 230 or gg[b] != gg[a] + 1:
                continue
            L = h[a:b].max()
            tocchi, minimo, avvisato = [], np.inf, None
            for k in range(a, z):
                oggi = k >= b
                if oggi and c[k] > L:                    # chiusura oltre: livello consumato
                    break
                if h[k] >= L * (1 - toll):
                    if not tocchi or minimo <= L * (1 - dist):
                        tocchi.append(k)
                    else:
                        tocchi[-1] = k
                    minimo = np.inf
                    if oggi and h[k] > L:                # solo l'ombra: il livello si sposta sulla nuova punta
                        L, avvisato = h[k], None
                else:
                    minimo = min(minimo, l[k])
                if oggi and len(tocchi) >= 2 and avvisato is None and h[k] <= L and (c[k] < o[k] or minimo <= L * (1 - dist)) and k + 1 < z:
                    avvisato = k
                    livello = float(L if lato == LONG else 1 / L)
                    segnali.append(Segnale(tecnica, lato, k, livello, valido=z - k - 1, arrivo_max=p["arrivo_max"], rientro=livello, max_candele=p["durata"],
                                           bersaglio=livello * (1 + lato * p["bersaglio"] / 100), voto=float(len(tocchi)),
                                           forma={"prima": int(tocchi[-1]), "tocchi": [int(x) for x in tocchi], "livello": livello}))
    return segnali
