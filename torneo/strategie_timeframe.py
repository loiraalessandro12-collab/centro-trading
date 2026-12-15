"""Le due migliori delle prove sui timeframe del 15/12/2026 (ricerca/tutti_i_timeframe_2026-12-15: metodo e
conversioni in STATO.md, numeri in RISULTATI.md), fuori concorso dal 15/12/2026 con 100 euro finti ciascuna.
Registrazione in centro/arena.py, spiegazioni in centro/motivi.py; misure e confronto con la ricerca in
ricerca/tf_in_gara_2026-12-15/.

1. v_turtle_sol: le Tartarughe solo long su solana, candele giornaliere. È la regola delle rotture della gara
   (torneo/strategie_video.rotture, regola «turtle», lati «L»): a 1 giorno la conversione «A» della ricerca lascia i
   parametri come sono (entrata sopra il massimo delle 20 candele prima, uscita sotto il minimo delle 10, stop a
   2 ATR(20) dall'entrata). Qui c'è solo la storia per lo storico fisso.

2. v_donchian_4h: la regola delle rotture con la media (v_donchian) su bitcoin a candele da 4 ore, conversione «A»
   (stessi giorni di calendario, 6 candele al giorno): entrata quando una candela da 4 ore chiude sopra il massimo
   delle 120 candele prima (20 giorni) ed è sopra la media esponenziale a 200 giorni; uscita sotto il minimo delle
   120 candele prima o sullo stop a 1,5 x radice(6) ATR(84) dall'entrata (ATR di 14 giorni; stessa distanza in prezzo
   dello stop a 1,5 ATR(14) giornaliero). Solo long, peso 0 o 1.
   Unica differenza dalla regola provata: la media a 200 giorni si calcola sulle chiusure giornaliere (00:00 UTC) e
   si legge sull'ultimo giorno chiuso alla fine della candela da 4 ore, invece che su 1.200 candele da 4 ore. La
   cache oraria della gara parte dal 5/10/2026 e non basta per 200 giorni; quella giornaliera parte dal 14/11/2024.
   Effetto misurato sul passato in ricerca/tf_in_gara_2026-12-15/RISULTATI.md.
   Candele da 4 ore con i confini UTC 00/04/08/12/16/20, costruite dalle candele orarie chiuse; si decide solo a
   candela chiusa. La decisione si scrive sull'ultima ora del blocco: il motore la esegue all'apertura dell'ora dopo,
   cioè all'apertura della candela da 4 ore successiva. Il peso deciso su un'ora passata non cambia più, perché usa
   solo ore e giorni già chiusi.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTENZA = "2026-12-15"
GIORNALIERE = "@1d"            # dati["BTC_EUR@1d"]: candele giornaliere chiuse (campo «giornalieri» in centro/arena.py)

K = 6                          # candele da 4 ore in un giorno
N_ROTTURA = 20 * K             # 120 candele = 20 giorni
N_ATR = 14 * K                 # 84 candele = 14 giorni
MOLT_STOP = 1.5 * math.sqrt(K)
GIORNI_MEDIA = 200
QUATTRO_ORE = pd.Timedelta(hours=4)
UN_ORA = pd.Timedelta(hours=1)
UN_GIORNO = pd.Timedelta(days=1)

# storico fisso: gli stessi dati e lo stesso inizio della ricerca (Binance in euro col cambio EURUSD del giorno prima,
# prova dal primo dato + riscaldamento della regola + 7 giorni: ricerca/tutti_i_timeframe_2026-12-15/prove_tf.py)
BARRE = os.path.join(LAB, "ricerca", "tutti_i_timeframe_2026-12-15", "dati", "barre")
INIZIO_SOL = "2020-09-08"      # SOLUSDT dall'11/8/2020 + 21 + 7 giorni
INIZIO_BTC = "2018-03-12"      # BTCUSDT dal 17/8/2017 + 200 + 7 giorni


def _atr(d: pd.DataFrame, n: int) -> pd.Series:
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def candele_4h(h: pd.DataFrame) -> pd.DataFrame:
    """Candele da 4 ore con i confini UTC 00/04/08/12/16/20 dalle candele orarie chiuse (indice = inizio della
    candela). Solo i blocchi finiti, cioè quelli la cui ultima ora è chiusa. «ultima» = l'ora del blocco su cui si
    scrive la decisione (di norma quella che chiude alle 4, alle 8...)."""
    if len(h) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "ultima"])
    blocco = h.index.floor("4h")
    g = h.groupby(blocco)
    q = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "volume": g["volume"].sum(),
                      "ultima": pd.Series(h.index, index=h.index).groupby(blocco).last()})
    return q[q.index + QUATTRO_ORE <= h.index[-1] + UN_ORA]


def _media_giornaliera(g: pd.DataFrame, fine: pd.DatetimeIndex) -> np.ndarray:
    """Media esponenziale a 200 giorni delle chiusure giornaliere, letta alla fine di ogni candela da 4 ore
    sull'ultimo giorno già chiuso (il giorno D chiude alle 00:00 UTC del giorno dopo)."""
    if len(g) == 0:
        return np.full(len(fine), np.nan)
    e = g["close"].astype(float).ewm(span=GIORNI_MEDIA, adjust=False).mean()
    pronta = pd.Series(e.to_numpy(), index=g.index + UN_GIORNO)
    pronta = pronta[~pronta.index.duplicated(keep="last")].sort_index()
    return pronta.reindex(fine, method="ffill").to_numpy(dtype=float)


def calcola(dati: dict, m: str = "BTC_EUR") -> pd.DataFrame:
    """Una riga per candela da 4 ore chiusa: livelli letti alla chiusura, peso deciso e perché."""
    q = candele_4h(dati[m])
    c = q["close"].to_numpy(dtype=float)
    hi = q["high"].rolling(N_ROTTURA).max().shift().to_numpy(dtype=float)
    lo = q["low"].rolling(N_ROTTURA).min().shift().to_numpy(dtype=float)
    a = (_atr(q, N_ATR) * MOLT_STOP).to_numpy(dtype=float)
    e = _media_giornaliera(dati[m + GIORNALIERE], q.index + QUATTRO_ORE)
    n = len(c)
    w = np.zeros(n)
    stop_ora = np.full(n, np.nan)       # stop in vigore dopo la decisione
    stop_prima = np.full(n, np.nan)     # stop in vigore prima della decisione (per spiegare un'uscita)
    motivo = np.full(n, "", dtype=object)
    pos, stop = 0, 0.0
    for i in range(n):
        if np.isnan(hi[i]) or np.isnan(a[i]):
            continue
        if pos > 0:
            stop_prima[i] = stop
            if c[i] <= stop or c[i] < lo[i]:
                motivo[i] = "stop" if c[i] <= stop else "canale"
                pos = 0
        if pos == 0 and c[i] > hi[i] and c[i] > e[i]:
            pos, stop = 1, c[i] - a[i]
            motivo[i] = "rottura"
        w[i] = pos
        if pos > 0:
            stop_ora[i] = stop
    return pd.DataFrame({"c": c, "hi": hi, "lo": lo, "e200": e, "stop": stop_ora, "stop_prima": stop_prima,
                         "w": w, "motivo": motivo, "ultima": q["ultima"].to_numpy()}, index=q.index)


def donchian_4h(dati: dict, m: str = "BTC_EUR") -> pd.DataFrame:
    """Pesi sulle candele orarie: la decisione di ogni candela da 4 ore chiusa vale dall'ultima ora del blocco fino
    alla decisione dopo."""
    h = dati[m]
    r = calcola(dati, m)
    w = pd.Series(r["w"].to_numpy(), index=pd.DatetimeIndex(r["ultima"]))
    return pd.DataFrame({m: w.reindex(h.index).ffill().fillna(0.0)}, index=h.index)


# ------------------------------------------------------------------------------------------------ spiegazioni
def _n(x: float) -> str:
    """Euro all'italiana senza decimali: 72.172."""
    if x is None or not np.isfinite(x):
        return "n.d."
    return f"{x:,.0f}".replace(",", ".")


def _frase(r) -> str:
    c, hi, lo, e = r["c"], r["hi"], r["lo"], r["e200"]
    if not np.isfinite(hi):
        return "non ci sono ancora 20 giorni di candele da 4 ore: resta fuori"
    base = f"bitcoin ha chiuso la candela da 4 ore a {_n(c)} €"
    if r["motivo"] == "rottura":
        return (f"{base}, sopra il massimo di 20 giorni ({_n(hi)} €) e sopra la media a 200 giorni ({_n(e)} €): "
                f"compra, stop a {_n(r['stop'])} €")
    if r["motivo"] == "stop":
        return f"{base}, sotto lo stop ({_n(r['stop_prima'])} €): vende"
    if r["motivo"] == "canale":
        return f"{base}, sotto il minimo di 20 giorni ({_n(lo)} €): vende"
    if r["w"] > 0:
        return (f"{base}: resta long dopo la rottura del massimo di 20 giorni; esce sotto {_n(lo)} € (minimo di "
                f"20 giorni) o sullo stop a {_n(r['stop'])} €")
    if c > hi:
        return (f"{base}, sopra il massimo di 20 giorni ({_n(hi)} €) ma sotto la media a 200 giorni ({_n(e)} €): "
                "resta fuori")
    return (f"{base}, sotto il massimo di 20 giorni ({_n(hi)} €); media a 200 giorni a {_n(e)} € "
            f"({'sopra' if c > e else 'sotto'}): nessuna rottura, resta fuori")


def _serve(r) -> str:
    if not np.isfinite(r["hi"]):
        return "Aspetta 20 giorni di candele da 4 ore."
    if r["w"] > 0:
        return f"Esce se una candela da 4 ore chiude sotto {_n(r['lo'])} € (minimo di 20 giorni) o sotto lo stop a {_n(r['stop'])} €."
    return (f"Compra se una candela da 4 ore chiude sopra {_n(r['hi'])} € (massimo di 20 giorni) restando sopra la "
            f"media a 200 giorni ({_n(r['e200'])} €).")


def spiega(dati: dict, idx, m: str = "BTC_EUR") -> tuple[list, str]:
    """Per centro/motivi.spiega: per ogni ora di idx la frase dell'ultima candela da 4 ore chiusa (la decisione in
    vigore) e cosa serve per la prossima mossa."""
    r = calcola(dati, m)
    if len(r) == 0:
        return ["non ci sono ancora candele da 4 ore chiuse: resta fuori"] * len(idx), ""
    frasi_blocchi = [_frase(x) for x in r.to_dict("records")]
    fine = pd.Series(np.arange(len(r)), index=pd.DatetimeIndex(r["ultima"]))
    j = fine.reindex(pd.DatetimeIndex(idx), method="ffill").to_numpy()
    frasi = ["la prima candela da 4 ore non è ancora chiusa: resta fuori" if not np.isfinite(x) else frasi_blocchi[int(x)]
             for x in j]
    return frasi, _serve(r.iloc[-1])


# ------------------------------------------------------------------------------------------------ storico fisso
def _barre(nome: str) -> pd.DataFrame:
    df = pd.read_pickle(os.path.join(BARRE, nome + ".pkl"))
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df.index.name = "tempo"
    return df


def storia_sol() -> tuple[dict, str]:
    """Dati e inizio dello storico fisso di v_turtle_sol: solana al giorno della ricerca (dall'11/8/2020)."""
    return {"SOL_EUR": _barre("SOL_1d")}, INIZIO_SOL


def storia_btc_4h() -> tuple[dict, str]:
    """Dati e inizio dello storico fisso di v_donchian_4h: bitcoin a 1 ora della ricerca (dal 17/8/2017) e le sue
    candele giornaliere (giorni UTC dalle stesse ore) per la media a 200 giorni."""
    return {"BTC_EUR": _barre("BTC_1h"), "BTC_EUR" + GIORNALIERE: _barre("BTC_1d")}, INIZIO_BTC
