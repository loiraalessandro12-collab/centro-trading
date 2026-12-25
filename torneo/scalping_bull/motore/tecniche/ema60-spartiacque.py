# -*- coding: utf-8 -*-
"""EMA 60 a 30 minuti, lo spartiacque: dopo un crollo e tanto tempo sotto, il primo ritorno sulla EMA 60 viene respinto: short verso il minimo del crollo.
Regole in tecniche/ema60-spartiacque.json (lui entra a 1 minuto: qui si usa la rottura del minimo della candela del tocco)."""
import numpy as np

from nucleo import SHORT, Segnale
from tecniche._attrezzi import corsa, visto

NOME, TF = "EMA 60 a 30 minuti, lo spartiacque", ["30m"]
PARAMETRI = {"discesa": 5.0, "sotto": 30, "tolleranza": 0.3, "attesa": 3, "lati": (SHORT,)}


def cerca(g, p=PARAMETRI, tecnica="ema60-spartiacque"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)                   # per lo short si guarda capovolto: il crollo diventa una salita sopra la media
        M = media(60)
        lontano = corsa(l > M * (1 + p["tolleranza"] / 100))
        n = corsa(c > M)
        for i in np.flatnonzero((l <= M * (1 + p["tolleranza"] / 100)) & (c > M)):
            if i < 260 or n[i] < p["sotto"] or lontano[i - 1] < p["sotto"] // 2:
                continue
            da = i - n[i] + 1
            cima = h[da:i].max()
            if (cima / l[max(0, da - 48):da + 1].min() - 1) * 100 < p["discesa"] or cima <= h[i] * 1.005:
                continue
            segnali.append(Segnale(tecnica, lato, int(i), v(h[i]), valido=p["attesa"], arrivo_max=3.0, segui=60, bersaglio=v(cima), forma={"prima": int(i), "livello": v(h[i])}))
    return segnali
