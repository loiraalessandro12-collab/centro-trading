# -*- coding: utf-8 -*-
"""La media che comanda: il prezzo sale appoggiandosi piu' volte alla stessa media senza mai chiuderci sotto; dopo l'ultimo appoggio
si entra sulla candelina, e si resta finche' una candela chiude oltre la media. Regole in tecniche/media-che-comanda.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import corsa, ultimi, visto

NOME, TF = "La media che comanda", ["5m", "30m"]
PARAMETRI = {"guardo": 12, "tocchi": 2, "tolleranza": 0.3, "piccola": 1 / 3, "sotto": 0.2, "attesa": 3, "medie": (223, 60, 10, 5), "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="media-che-comanda"):
    p = {**PARAMETRI, **p}
    segnali, N = [], p["guardo"]
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        corpo = np.abs(c - o)
        piccola = corpo < p["piccola"] * ultimi(corpo, 20, np.mean)
        presa = np.zeros(g.n, bool)
        for m in p["medie"]:                                   # dalla piu' lenta: a parita' comanda lei
            M = media(m)
            tocca = l <= M * (1 + p["tolleranza"] / 100)
            quanti = ultimi(tocca, N, np.sum)
            ok = (corsa(c >= M) >= N + 1) & (quanti >= p["tocchi"]) & piccola & ~presa
            ok[1:] &= tocca[:-1]
            ok[:230] = False
            for i in np.flatnonzero(ok):
                presa[i] = True
                fondo = l[i - N + 1:i + 1].min()
                segnali.append(Segnale(tecnica, lato, int(i), v(h[i]), valido=p["attesa"], annulla=v(fondo), stop=v(fondo * (1 - p["sotto"] / 100)), segui=m,
                                       voto=float(quanti[i]), forma={"prima": int(i - 1), "livello": v(h[i]), "media": m}))
    return segnali
