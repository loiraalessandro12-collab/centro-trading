# -*- coding: utf-8 -*-
"""Cambio Shimano: il prezzo resta a lungo nel canale fra EMA 60 ed EMA 223; si entra quando supera la 223 (e il massimo
toccato nel canale). Fuori se una candela chiude di nuovo dentro; in guadagno, fino all'incrocio delle due medie.
Regole in tecniche/cambio-shimano.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale

NOME, TF = "Cambio Shimano", ["5m", "30m"]
PARAMETRI = {
    "canale": 20,       # candele chiuse fra le due medie (scelto da noi; 16 per lui erano poche, 35 bene, 10 nel suo indicatore)
    "sporche": 0.2,     # quota di chiusure oltre la EMA 60 tollerata (nel suo caso perfetto, AXS, sono 5 su 35)
    "dall_incrocio": 60,  # candele dall'ultimo incrocio (scelto da noi; lui dice «ore»)
    "pulizia": 0.15,    # %: quanto l'ombra puo' aver bucato la 223 (scelto da noi, dai suoi esempi)
    "vicino": 0.5,      # %: distanza dal livello per avvisare (scelto da noi)
    "lati": (LONG, SHORT),
}


def corsa(x):
    """Quante candele di fila, fino a questa, rispettano la condizione."""
    n = np.arange(1, len(x) + 1)
    return n - np.maximum.accumulate(np.where(x, 0, n))


def cerca(g, p=PARAMETRI, tecnica="cambio-shimano"):
    p = {**PARAMETRI, **p}
    a, b = g.ema(60), g.ema(223)
    N = p["canale"]
    fra = (g.c > np.minimum(a, b)) & (g.c < np.maximum(a, b))
    dentro = corsa(fra)
    quante = np.convolve(fra.astype(float), np.ones(N))[:g.n]            # quante delle ultime N candele chiudono fra le due medie
    eta = corsa(np.concatenate([[False], np.sign(a[1:] - b[1:]) == np.sign(a[:-1] - b[:-1])]))
    segnali = []
    for lato in p["lati"]:
        # nessuna chiusura oltre la 223, poche oltre la 60, e l'ultima candela dentro il canale
        ok = fra & (corsa((b - g.c) * lato > 0) >= N) & (quante >= N * (1 - p["sporche"])) & (eta >= p["dall_incrocio"]) & ((b - a) * lato > 0)
        ok[:460] = False
        for i in np.flatnonzero(ok):
            nato = i - max(N, dentro[i]) + 1
            estremo = g.h[nato:i + 1].max() if lato == LONG else g.l[nato:i + 1].min()
            livello = max(b[i], estremo) if lato == LONG else min(b[i], estremo)
            if abs(livello / b[i] - 1) * 100 > p["pulizia"] or abs(livello / g.c[i] - 1) * 100 > p["vicino"]:
                continue
            segnali.append(Segnale(tecnica, lato, int(i), float(livello), valido=1, segui=223, incrocio=True, voto=float(dentro[i]),
                                   forma={"prima": int(nato), "livello": float(livello)}))
    return segnali
