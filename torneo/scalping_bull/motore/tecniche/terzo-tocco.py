# -*- coding: utf-8 -*-
"""Terzo tocco: un prezzo che ha respinto il mercato almeno due volte; si entra quando alla terza lo supera.
Se una candela chiude oltre il livello, il livello e' consumato; se lo supera solo con l'ombra, il livello si sposta li'.
Regole in tecniche/terzo-tocco.json. Al contrario (minimi) per lo short."""
import numpy as np

from nucleo import LONG, SHORT, Segnale

NOME, TF = "Terzo tocco", ["5m", "30m"]
PARAMETRI = {
    "tocchi": 2,          # detto: due gia' fatti, si entra al terzo
    "tolleranza": 0.3,    # % scelta da noi (nei video da 0,04 a 1,5)
    "distacco": 0.5,      # % di ritorno fra un tocco e l'altro, scelta da noi (lui: almeno una candela rossa)
    "vita": 96,           # candele in cui un livello resta buono, scelta da noi
    "attesa": 96,         # l'ordine resta finche' vive il livello
    "arrivo_max": 3.0,    # «dritto per dritto» non si entra
    "bersaglio": 2.0,     # %: il 2 e' un suo esempio, non una regola
    "durata": 0,          # 1 = esce alla chiusura della candela che ha rotto (detto, versione lenta)
    "lati": (LONG, SHORT),
}


def livelli(h, l, c, o, toll, dist, vita, quanti):
    """Scorre le candele una volta sola e restituisce [(i, livello, [tocchi])] quando il numero di tocchi e' raggiunto."""
    fuori, attivi = [], []
    cima, dove = h[0], 0                                  # massimo in formazione
    for k in range(1, len(c)):
        restano = []
        for v in attivi:                                   # v = [livello, tocchi, minimo dopo l'ultimo tocco, nato, avvisato]
            L = v[0]
            if c[k] > L or k - v[3] > vita:
                continue
            if h[k] >= L * (1 - toll):
                if v[2] <= L * (1 - dist):
                    v[1].append(k)
                else:
                    v[1][-1] = k
                v[2] = np.inf
                if h[k] > L:
                    v[0], v[4] = h[k], False
            else:
                v[2] = min(v[2], l[k])
                # confermato: dopo il tocco il prezzo e' tornato indietro con almeno una candela contraria
                if len(v[1]) >= quanti and not v[4] and (c[k] < o[k] or v[2] <= L * (1 - dist)):
                    v[4] = True
                    fuori.append((k, v[0], list(v[1])))
            restano.append(v)
        attivi = restano
        if h[k] >= cima:
            cima, dove = h[k], k
        elif l[k] <= cima * (1 - dist):
            if not any(abs(v[0] / cima - 1) <= toll for v in attivi):
                attivi.append([cima, [dove], min(l[dove + 1:k + 1]), dove, False])
            cima, dove = h[k], k
    return fuori


def cerca(g, p=PARAMETRI, tecnica="terzo-tocco"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        # lo short e' lo stesso disegno capovolto: si lavora su 1/prezzo, cosi' le percentuali restano giuste
        h, l, c, o = (g.h, g.l, g.c, g.o) if lato == LONG else (1 / g.l, 1 / g.h, 1 / g.c, 1 / g.o)
        for i, L, tocchi in livelli(h.tolist(), l.tolist(), c.tolist(), o.tolist(), p["tolleranza"] / 100, p["distacco"] / 100, p["vita"], p["tocchi"]):
            if i < 230:
                continue
            livello = float(L if lato == LONG else 1 / L)
            segnali.append(Segnale(tecnica, lato, i, livello, valido=p["attesa"], arrivo_max=p["arrivo_max"], rientro=livello, max_candele=p["durata"],
                                   bersaglio=livello * (1 + lato * p["bersaglio"] / 100), voto=float(len(tocchi)),
                                   forma={"prima": tocchi[-1], "tocchi": tocchi, "livello": livello}))
    return segnali
