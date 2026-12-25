# -*- coding: utf-8 -*-
"""Rimbalzo, primo tocco di 60 o 223: dopo una salita forte il prezzo scende dritto e tocca per la prima volta quella media: long sul
martello, o sulla rottura della candela piccola. Fuori se una candela chiude sotto il minimo della figura. Regole in tecniche/rimbalzo-primo-tocco.json."""
import numpy as np

from nucleo import LONG, Segnale
from tecniche._attrezzi import corsa, ultimi, visto

NOME, TF = "Rimbalzo: primo tocco di 60 o 223", ["5m"]
PARAMETRI = {"salita": 9.0, "tocco": 0.4, "ombra": 2.0, "piccola": 0.5, "scende": 4, "attesa": 3, "medie": (223, 60), "lati": (LONG,)}


def cerca(g, p=PARAMETRI, tecnica="rimbalzo-primo-tocco"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        e10, corpo = media(10), np.abs(c - o)
        medio = ultimi(corpo, 20, np.mean)
        giu = np.concatenate([[False], h[1:] < h[:-1]]).astype(float)
        scesi = ultimi(giu, 6, np.sum)                              # quante delle ultime 6 candele hanno un massimo piu' basso
        for m in p["medie"]:
            M = media(m)
            tocca = l <= M * (1 + p["tocco"] / 100)
            lontano = corsa(~tocca)
            for i in np.flatnonzero(tocca[1:] & (lontano[:-1] >= 12)) + 1:
                n = int(lontano[i - 1])
                nato = i - n                                        # prima candela dopo l'ultimo contatto
                if i < 300 or nato < 1:
                    continue
                cima = h[nato:i].max()
                if (cima / c[nato - 1] - 1) * 100 < p["salita"] or (i - nato) > 576:
                    continue
                # per due candele si puo' formare la figura: martello, o candela piccola
                for j in (i, i + 1):
                    if j >= g.n or c[j] < M[j] or scesi[j] < p["scende"] or c[j] > e10[j]:
                        continue
                    sotto = min(o[j], c[j]) - l[j]
                    martello = sotto >= p["ombra"] * max(corpo[j], 1e-12) and sotto > 0
                    if not (martello or corpo[j] < p["piccola"] * medio[j - 1]):
                        continue
                    segnali.append(Segnale(tecnica, lato, int(j), v(h[j]), valido=p["attesa"], annulla_chiusura=v(l[j]), rientro=v(l[j]),
                                           **({"verso": 60, "bersaglio": v(media(60)[j])} if m == 223 and media(60)[j] > h[j] * 1.003 else {"bersaglio": v(cima)}),
                                           forma={"prima": int(nato), "livello": v(h[j]), "media": m, "tipo": "martello" if martello else "candelina"}))
                    break
    return sorted(segnali, key=lambda s: s.i)
