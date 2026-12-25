# -*- coding: utf-8 -*-
"""Viagra al rialzo: una salita lunga tutta sopra la EMA 5 (o la 10), senza pause; al primo segno di stanchezza si va SHORT,
con obiettivo la EMA 10 e poi altrettanto sotto. Regole in tecniche/viagra-rialzo.json. `specchio` = la discesa, operazione long."""
import numpy as np

from nucleo import LONG, SHORT, Segnale

NOME, TF = "Viagra al rialzo", ["5m"]
PARAMETRI = {
    "candele_min": 15,    # detto (20 nel suo indicatore del 2022)
    "tolleranza": 0.1,    # % scelta da noi
    "candelina": 0.35,    # quota del corpo medio delle ultime 10, scelta da noi
    "attesa": 3,          # scelta da noi: negli esempi entra entro 1-3 candele
    "spazio_min": 0.8,    # % fino alla EMA 10, scelta da noi (deve valere la pena)
    "lato": SHORT,
}


def corsa(x):
    n = np.arange(1, len(x) + 1)
    return n - np.maximum.accumulate(np.where(x, 0, n))


def cerca(g, p=PARAMETRI, tecnica="viagra-rialzo"):
    p = {**PARAMETRI, **p}
    su = p["lato"] == SHORT                                  # la salita di cui si vende la stanchezza
    h, l, c, o = (g.h, g.l, g.c, g.o) if su else (1 / g.l, 1 / g.h, 1 / g.c, 1 / g.o)
    e5, e10 = (g.ema(5), g.ema(10)) if su else (1 / g.ema(5), 1 / g.ema(10))
    t = 1 - p["tolleranza"] / 100
    r5, r10 = corsa(c >= e5 * t), corsa(c >= e10 * t)
    corpo = np.abs(c - o)
    medio = np.convolve(corpo, np.ones(10) / 10)[:g.n]
    segnali, ultimo = [], (-99, 0.0)                         # ultimo segnale: candela e massimo della salita
    for i in np.flatnonzero(r10 >= p["candele_min"]):
        if i < 230:
            continue
        n = r5[i] if r5[i] >= p["candele_min"] else r10[i]
        M = e5[i] if r5[i] >= p["candele_min"] else e10[i]
        nato = i - n + 1
        cima = h[nato:i + 1].max()
        piccola = corpo[i] < p["candelina"] * medio[i - 1]
        respinta = h[i] >= cima and c[i] < (h[i] + l[i]) / 2
        sfiora = l[i] <= M <= c[i]
        # un nuovo massimo subito dopo un segnale non lo annulla: il livello passa al minimo di questa candela (e' cosi' che entra su NKN)
        spostato = i - ultimo[0] <= p["attesa"] and h[i] > ultimo[1]
        if not (piccola or respinta or sfiora or spostato):
            continue
        L = l[i]
        if (L / e10[i] - 1) * 100 < p["spazio_min"]:
            continue
        ultimo = (i, cima)
        v = (lambda x: float(x)) if su else (lambda x: float(1 / x))
        lato = SHORT if su else LONG
        segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=p["attesa"], annulla=v(cima), stop=v(cima), pareggio=v(e10[i]), bersaglio=v(e10[i] - (L - e10[i])),
                               voto=float(piccola) + float(respinta) + float(sfiora), forma={"prima": int(nato), "livello": v(L), "tipo": "candelina" if piccola else "respinta" if respinta else "sfiora" if sfiora else "nuovo massimo"}))
    return segnali
