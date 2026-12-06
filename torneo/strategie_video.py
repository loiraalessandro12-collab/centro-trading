"""Regole dei video del 6/12/2026 entrate nella gara FUORI CONCORSO (richiesta di Alessandro: «voglio avere più
cose anche di ritorni», long e short). Provate prima in torneo/video_rotture.py (dati fino al 2026-10) e fissate
PRIMA della partenza dal vivo (2026-12-07): da qui non si cambiano.

Differenza con la prova di video_rotture.py: qui la decisione si prende solo alla chiusura della candela e si
esegue all'apertura della successiva, come tutte le strategie della gara; anche lo stop si controlla sulla
chiusura (nella prova si controllava sui minimi e massimi della candela).

Ogni funzione riceve {mercato: DataFrame con open, high, low, close} e restituisce i pesi decisi a ogni chiusura
(1 = tutto long, −1 = tutto short, 0 = liquidità).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _atr(d: pd.DataFrame, n: int) -> pd.Series:
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def rotture(dati: dict, m: str, regola: str = "turtle", lati: str = "L") -> pd.DataFrame:
    """regola «turtle»: entra sul massimo (minimo per lo short) delle 20 candele prima, esce sul minimo (massimo)
    delle 10 candele prima, stop a 2 ATR(20) dall'entrata.
    regola «donchian»: entra sul massimo/minimo delle 20 candele prima solo dalla parte giusta della media
    esponenziale a 200 (sopra per i long, sotto per gli short), esce sul canale opposto a 20, stop a 1,5 ATR(14).
    lati: «L» solo long, «S» solo short, «LS» tutti e due."""
    d = dati[m]
    c = d["close"].values
    hi20 = d["high"].rolling(20).max().shift().values
    lo20 = d["low"].rolling(20).min().shift().values
    hi10 = d["high"].rolling(10).max().shift().values
    lo10 = d["low"].rolling(10).min().shift().values
    e200 = d["close"].ewm(span=200, adjust=False).mean().values
    a = (_atr(d, 20) * 2.0 if regola == "turtle" else _atr(d, 14) * 1.5).values
    pos, stop = 0, 0.0
    w = np.zeros(len(c))
    for i in range(len(c)):
        if np.isnan(hi20[i]) or np.isnan(a[i]):
            continue
        if pos > 0:
            uscita = lo10[i] if regola == "turtle" else lo20[i]
            if c[i] <= stop or c[i] < uscita:
                pos = 0
        elif pos < 0:
            uscita = hi10[i] if regola == "turtle" else hi20[i]
            if c[i] >= stop or c[i] > uscita:
                pos = 0
        if pos == 0:
            su = c[i] > hi20[i] and (regola == "turtle" or c[i] > e200[i])
            giu = c[i] < lo20[i] and (regola == "turtle" or c[i] < e200[i])
            if su and "L" in lati:
                pos, stop = 1, c[i] - a[i]
            elif giu and "S" in lati:
                pos, stop = -1, c[i] + a[i]
        w[i] = pos
    return pd.DataFrame({m: w}, index=d.index)
