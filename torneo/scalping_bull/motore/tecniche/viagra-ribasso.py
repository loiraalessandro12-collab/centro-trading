# -*- coding: utf-8 -*-
"""Viagra al ribasso: una discesa lunga tutta sotto la EMA 10; una candela la tocca, il prezzo riposa e poi supera quel massimo: LONG verso la
EMA 60. Fuori se una candela richiude sotto il livello o, dopo, sotto la EMA 10. Regole in tecniche/viagra-ribasso.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import corsa, ultimi, visto

NOME, TF = "Viagra al ribasso", ["5m"]
PARAMETRI = {"candele_min": 15, "riposo": 1, "tolleranza": 0.1, "vicino": 0.05, "attesa": 5, "spazio_min": 0.8, "incrocio": 60, "grande": 2.0, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="viagra-ribasso"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        M, e60, e223 = media(10), media(60), media(223)
        sotto = corsa(c <= M * (1 + p["tolleranza"] / 100))
        corpo = np.abs(c - o)
        medio = ultimi(corpo, 20, np.mean)
        eta = corsa(np.concatenate([[False], np.sign(e60[1:] - e223[1:]) == np.sign(e60[:-1] - e223[:-1])]))
        T = (sotto >= p["candele_min"]) & (h >= M * (1 - p["vicino"] / 100)) & (c < M)
        for k in np.flatnonzero(T):
            i = k + p["riposo"]
            if k < 230 or i >= g.n:
                continue
            L = h[k]
            if (h[k + 1:i + 1] > L).any() or (c[k + 1:i + 1] >= L).any() or (e60[i] / L - 1) * 100 < p["spazio_min"]:
                continue
            if e60[i] < e223[i] and eta[i] < p["incrocio"]:            # il primo rimbalzo dopo l'incrocio al ribasso si lascia stare
                continue
            if all(c[j] > o[j] and corpo[j] > p["grande"] * medio[j - 2] for j in (i - 1, i)):
                continue
            segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=p["attesa"], arrivo_max=3.0, rientro=v(L), segui=10, verso=60, bersaglio=v(e60[i]), voto=float(sotto[k]),
                                   forma={"prima": int(k), "livello": v(L)}))
    return segnali
