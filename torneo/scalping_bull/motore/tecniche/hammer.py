# -*- coding: utf-8 -*-
"""Hammer: ombra lunga che buca una media (EMA 10, 60 o 223) e chiusura di nuovo dall'altra parte. Si entra solo se la candela dopo supera l'estremo.
Stop sul minimo dell'ombra; se e' troppo lontano, si esce alla chiusura oltre la media. Regole in tecniche/hammer.json."""
import numpy as np

from nucleo import LONG, SHORT, Segnale
from tecniche._attrezzi import ultimi, visto

NOME, TF = "Hammer", ["30m", "1h"]
PARAMETRI = {"ombra": 2.5, "quota": 0.6, "spazio": 1.0, "stop_massimo": 2.0, "prima": 100, "lati": (LONG, SHORT)}


def cerca(g, p=PARAMETRI, tecnica="hammer"):
    p = {**PARAMETRI, **p}
    segnali = []
    for lato in p["lati"]:
        h, l, c, o, media, v = visto(g, lato)
        sotto, sopra, corpo = np.minimum(o, c) - l, h - np.maximum(o, c), np.abs(c - o)
        forma = (sotto >= p["ombra"] * corpo) & (sotto >= p["quota"] * (h - l)) & (sopra <= sotto / 3) & (h > l)
        medie = {n: media(n) for n in (223, 60, 10)}
        buca = np.zeros(g.n, int)
        for n in (10, 60, 223):                                  # se ne buca piu' d'una vale la piu' lenta
            buca[(l < medie[n]) & (c > medie[n])] = n
        massimo = ultimi(h, p["prima"], np.max)
        for i in np.flatnonzero(forma & (buca > 0)):
            if i < 230:
                continue
            L, M = float(h[i]), float(medie[buca[i]][i])
            avanti = [float(m[i]) for m in medie.values() if m[i] > L]
            if avanti and (min(avanti) / L - 1) * 100 < p["spazio"]:   # una media attaccata: manca lo spazio
                continue
            stop, rientro = float(l[i]) * 0.9995, float("nan")
            if (L / stop - 1) * 100 > p["stop_massimo"]:
                if (L / M - 1) * 100 > p["stop_massimo"]:
                    continue
                stop, rientro = float("nan"), M
            meta = min(avanti) if avanti else float(massimo[i]) if massimo[i] > L * (1 + p["spazio"] / 100) else float("nan")
            segnali.append(Segnale(tecnica, lato, int(i), v(L), valido=1, stop=v(stop), rientro=v(rientro), bersaglio=v(meta), segui=0 if meta == meta else 10,
                                   voto=float(buca[i] >= 60), forma={"prima": int(i), "livello": v(L), "media": int(buca[i])}))
    return segnali
