# -*- coding: utf-8 -*-
"""Bud invalidato: una candela ha chiuso sotto il minimo del Bud, ma la sua riga resta buona. Se il prezzo ci torna sotto, riposa almeno
due candele e la supera, si entra. Uscita come nel Bud. Regole in tecniche/bud-invalidato.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import bud, prima_media, visto

NOME, TF = "Bud invalidato", ["5m", "30m"]
PARAMETRI = {"riposo": 2, "vicinanza": 1.0, "scadenza": 100, "attesa": 5, "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="bud-invalidato"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        lente, visti = (media(60), media(223)), set()
        for s in bud(g, riposo=2, lati=(lato,)):
            k = s.forma["prima"]
            L, fine = float(h[k]), min(k + 1 + p["scadenza"], g.n)
            rotta = np.flatnonzero(c[k + 1:fine] < l[k])
            if not len(rotta):
                continue
            j = k + 1 + int(rotta[0])                              # la candela che invalida
            if (h[k + 1:j + 1] > L).any():
                continue
            vicine = 0
            for i in range(j + 1, fine):
                if h[i] > L:                                        # riga superata: la storia finisce qui
                    break
                vicine = vicine + 1 if l[i] >= L * (1 - p["vicinanza"] / 100) and c[i] < L else 0
                if vicine >= p["riposo"] and i not in visti:
                    visti.add(i)
                    b = prima_media(lente, i, L) or L * h[k] / l[k]
                    segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=p["attesa"], annulla_chiusura=v(L * (1 - p["vicinanza"] / 100)), arrivo_max=3.0,
                                           rientro=v(L), bersaglio=v(b), forma={"prima": int(k), "livello": v(L), "rotto": int(j)}))
                    break
    return sorted(segnali, key=lambda s: s.i)
