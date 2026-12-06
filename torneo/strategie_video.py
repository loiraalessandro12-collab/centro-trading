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


# ---------------------------------------------------------------- 6/12/2026 sera: le 5 opzioni «più ritorni»
# Richiesta di Alessandro: «provale tutte». Regole fissate PRIMA di guardare i risultati e prima della partenza
# fuori concorso (2026-12-07).

def monete_tartaruga(dati: dict, chiave_btc: str = "BTC_EUR", K: int = 5, L: int = 14, n_universo: int = 20,
                     storia: int = 120) -> pd.DataFrame:
    """Monete forti + Tartaruga: ogni domenica si scelgono, fra le n_universo monete più scambiate negli ultimi
    30 giorni, le K più salite negli ultimi L giorni (solo se salite), a pesi uguali; si tengono SOLO nei giorni
    in cui la Tartaruga su bitcoin (rotture, regola turtle, solo long) è dentro. Se la Tartaruga esce a metà
    settimana si esce subito; se rientra a metà settimana si comprano le monete scelte l'ultima domenica.
    Stessa scelta delle monete del Profilo 5 (torneo/strategie.momentum_monete): cambia solo il filtro su bitcoin."""
    chiavi = list(dati)
    idx = None
    for m in chiavi:
        idx = dati[m].index if idx is None else idx.union(dati[m].index)
    C = pd.DataFrame({m: dati[m]["close"].reindex(idx) for m in chiavi})
    if all("qv" in dati[m].columns for m in chiavi):
        V = pd.DataFrame({m: dati[m]["qv"].reindex(idx) for m in chiavi})
    else:
        V = pd.DataFrame({m: (dati[m]["volume"] * dati[m]["close"]).reindex(idx) for m in chiavi})
    vol30 = V.rolling(30, min_periods=20).mean()
    eta = C.notna().cumsum()
    ok = C.notna() & (eta >= storia) & vol30.notna()
    U = (vol30.where(ok).rank(axis=1, ascending=False) <= n_universo) & ok
    dentro = rotture({chiave_btc: dati[chiave_btc]}, chiave_btc, "turtle", "L")[chiave_btc]
    dentro = dentro.reindex(idx).ffill().fillna(0.0) > 0
    mom = C / C.shift(L) - 1
    scelta = pd.DataFrame(np.nan, index=idx, columns=chiavi)
    for t in idx[idx.dayofweek == 6]:
        m = mom.loc[t].where(U.loc[t]).dropna()
        m = m[m > 0].sort_values(ascending=False).head(K)
        riga = pd.Series(0.0, index=chiavi)
        riga[m.index] = 1.0 / K
        scelta.loc[t] = riga
    scelta = scelta.ffill().fillna(0.0)
    return scelta.mul(dentro.astype(float), axis=0)


def nasdaq_e_oro(dati: dict, n: int = 150) -> pd.DataFrame:
    """Nasdaq ×2 + oro: metà del capitale segue la strategia «nasdaq2» della gara (ETF LQQ a leva 2 quando il
    Nasdaq in dollari è sopra la media a 150 giorni di borsa, altrimenti liquidità all'€STR), l'altra metà è oro
    (PAXG) tenuto. Calendario dell'oro (7 giorni): nel fine settimana l'ETF tiene il peso di venerdì."""
    from torneo import strategie_ricerca as SR
    idx = dati["ORO_EUR"].index
    nq = SR.nasdaq_leva_filtro(dati, n=n)
    nq = nq.reindex(nq.index.union(idx)).ffill().reindex(idx).fillna(0.0)
    W = pd.DataFrame({"ORO_EUR": 0.5, "LQQ_EUR": 0.5 * nq["LQQ_EUR"], "LIQ": 0.5 * nq["LIQ"], "QQQ_USD": 0.0}, index=idx)
    prima = nq.sum(axis=1) == 0          # prima che il Nasdaq abbia 150 giorni: quella metà sta in liquidità
    W.loc[prima, "LIQ"] = 0.5
    return W
