# -*- coding: utf-8 -*-
"""Saldi: la moneta e' scesa tanto in 24 ore, si ferma di lato sotto la EMA 60; si compra quando supera il tetto del laterale e la 60, con
obiettivo la EMA 223. Regole in tecniche/saldi.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import corsa, ultimi, visto

NOME, TF = "Saldi", ["5m"]
PARAMETRI = {"calo": 15.0, "durata": 12, "larghezza": 3.0, "attesa": 6, "spazio": 0.8, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="saldi"):
    p = {**PARAMETRI, **p}
    segnali, giorno = [], 1440 // g.minuti
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        e60, e223 = media(60), media(223)
        calo = np.concatenate([np.full(giorno, np.nan), (c[giorno:] / c[:-giorno] - 1) * 100])
        tetto, piano = ultimi(h, p["durata"], np.max), ultimi(l, p["durata"], np.min)
        sotto = corsa(c < e60)
        ok = (calo <= -p["calo"]) & (e60 < e223) & (sotto >= p["durata"]) & ((tetto / piano - 1) * 100 <= p["larghezza"])
        for i in np.flatnonzero(ok):
            L = max(tetto[i], e60[i])
            if i < 300 or (e223[i] / L - 1) * 100 < p["spazio"]:
                continue
            segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=p["attesa"], annulla=v(piano[i]), arrivo_max=3.0, stop=v(piano[i]), verso=223, bersaglio=v(e223[i]),
                                   forma={"prima": int(i - p["durata"] + 1), "livello": v(L), "calo": float(calo[i])}))
    return segnali
