# -*- coding: utf-8 -*-
"""Rottura della EMA 10 giornaliera: la moneta chiude da tanti giorni sotto la EMA 10 del giornaliero e ci arriva vicino; a 30 minuti batte due
volte sullo stesso prezzo; si entra quando lo supera insieme alla media. Regole in tecniche/rottura-ema10-daily.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import visto

NOME, TF = "Rottura della EMA 10 giornaliera", ["30m"]
PARAMETRI = {"giorni": 10, "distanza": 1.5, "tolleranza": 0.3, "guardo": 48, "attesa": 6, "lati": (LONG,)}
GIORNO = 86_400_000


def cerca(g, p=PARAMETRI, tecnica="rottura-ema10-daily"):
    p = {**PARAMETRI, **p}
    segnali = []
    giorno = g.t // GIORNO
    primi = np.flatnonzero(np.diff(giorno, prepend=-1))             # la prima candela di ogni giorno
    if len(primi) < p["giorni"] + 10:                               # dal vivo arrivano 999 candele da 30 minuti: 21 giorni scarsi
        return segnali
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        fine = np.append(primi[1:], g.n) - 1
        dh, dc = np.maximum.reduceat(h, primi), c[fine]
        e = np.empty(len(dc)); e[0] = dc[0]
        for x in range(1, len(dc)):
            e[x] = e[x - 1] + (dc[x] - e[x - 1]) * 2 / 11
        quale = np.searchsorted(primi, np.arange(g.n), "right") - 1 # il giorno (ancora aperto) di ogni candela
        for d in range(p["giorni"] + 10, len(primi)):               # d = giorno aperto: si usano solo i giorni gia' chiusi
            q = slice(d - p["giorni"], d)
            if (dc[q] >= e[q]).any():
                continue
            M = e[d - 1]
            ombre = [dh[x] for x in range(d - 10, d) if dh[x] > e[x]]
            meta = max(ombre) if ombre and max(ombre) < M * 1.03 else M
            for i in range(max(primi[d], 300), fine[d] + 1):
                if quale[i] != d or not (0 <= (meta / c[i] - 1) * 100 <= p["distanza"]):
                    continue
                da = max(0, i - p["guardo"] + 1)
                # due massimi separati allo stesso prezzo, vicini al livello del giornaliero
                pezzo = h[da:i + 1]
                cime = [x for x in range(2, len(pezzo) - 1) if pezzo[x] >= pezzo[max(0, x - 2):x + 2].max() and abs(pezzo[x] / meta - 1) * 100 <= 1.0]
                if len(cime) < 2:
                    continue
                a = max(cime, key=lambda x: pezzo[x])
                b = [x for x in cime if abs(x - a) >= 3 and abs(pezzo[x] / pezzo[a] - 1) * 100 <= p["tolleranza"]]
                if not b:
                    continue
                L = max(float(pezzo[a]), float(M), float(h[i]))
                segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=p["attesa"], arrivo_max=3.0, rientro=v(L), pareggio=v(L * 1.015), segui=60,
                                       forma={"prima": int(da + min(a, b[0])), "livello": v(L), "media_giorno": v(M)}))
    return segnali
