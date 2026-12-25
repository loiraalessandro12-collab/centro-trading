# -*- coding: utf-8 -*-
"""Emersione: dopo una discesa lunga la EMA 60 si avvicina da sotto alla 223, il prezzo si ferma di lato e poi supera il tetto e la 223: long
fino a quando la 60 supera la 223. Regole in tecniche/emersione.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import corsa, ultimi, visto

NOME, TF = "Emersione", ["5m", "30m"]
PARAMETRI = {"sotto": 200, "distanza": 0.6, "durata": 10, "larghezza": 1.5, "alto": 2.0, "attesa": 5, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="emersione"):
    p = {**PARAMETRI, **p}
    segnali, scala = [], (g.minuti / 5) ** 0.5                      # a 30 minuti il laterale e' piu' largo: scala con la radice del tempo
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        e60, e223 = media(60), media(223)
        sotto = corsa(e60 < e223)
        d = (e223 / e60 - 1) * 100
        tetto, piano = ultimi(h, p["durata"], np.max), ultimi(l, p["durata"], np.min)
        cala = np.concatenate([np.zeros(p["durata"], bool), d[p["durata"]:] < d[:-p["durata"]]])
        ok = (sotto >= p["sotto"]) & (d <= p["distanza"]) & cala & ((tetto / piano - 1) * 100 <= p["larghezza"] * scala)
        for i in np.flatnonzero(ok):
            L = max(tetto[i], e223[i])
            if i < 460 or (L / e223[i] - 1) * 100 > p["alto"] or (e223[i] / tetto[i] - 1) * 100 > p["distanza"]:
                continue
            segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=p["attesa"], annulla=v(piano[i]), arrivo_max=3.0, stop=v(piano[i]), incrocio=True,
                                   forma={"prima": int(i - p["durata"] + 1), "livello": v(L)}))
    return segnali
