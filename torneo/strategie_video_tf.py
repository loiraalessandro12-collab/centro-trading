"""Le 3 migliori regole dei video provate su più timeframe il 15/12/2026 (ricerca/video_tutti_tf_2026-12-15/
parte_esistenti: metodo e conversioni in STATO.md, numeri in RISULTATI.md), fuori concorso dal 15/12/2026 con 100 euro
finti ciascuna, una per famiglia. Registrazione in centro/arena.py, spiegazioni in centro/motivi.py; controllo dei pesi
contro la ricerca in ricerca/video_tutti_tf_2026-12-15/parte_esistenti/controlli_gara.py.

1. v_rsi70_eth_4h «Ghepardo 4h»: RSI sopra 70 come spinta (G06, Unbiased Trading) su ether a candele da 4 ore, il
   grafico del video (conversione «B»: numeri come sono). RSI 14 di Wilder sulle chiusure da 4 ore; compra quando
   l'RSI sale sopra 70 (la candela prima era a 70 o sotto), vende quando scende sotto 30. Niente stop, solo long, peso
   0 o 1. Candele da 4 ore con i confini UTC 00/04/08/12/16/20 dalle orarie chiuse (strategie_timeframe.candele_4h,
   come Gheppio 4h); la decisione si scrive sull'ultima ora del blocco e il motore la esegue all'apertura del blocco
   dopo.

2. v_alligator_1h «Caimano 1h»: Alligatore di Williams (riga 83 dell'inventario, TradeIQ) con lo schema R1, bitcoin a
   1 ora, conversione «A» (stessi giorni, 24 candele al giorno). Prezzo mediano (massimo + minimo) / 2; mascella =
   media di Wilder di 312 ore (13 giorni) spostata di 192 ore (8 giorni); labbra = media di Wilder di 120 ore (5
   giorni) spostata di 72 ore (3 giorni). Compra quando le labbra incrociano sopra la mascella con la chiusura sopra
   la media esponenziale di 4.800 ore (200 giorni); stop a 1,5 x radice(24) ATR(336 ore) dalla chiusura del segnale
   (stessa distanza in prezzo di 1,5 ATR(14) giornaliero); vende quando le labbra incrociano sotto la mascella o
   un'ora chiude sotto lo stop. Solo long, peso 0 o 1.
   Partenza della media a 200 giorni: la cache oraria della gara parte dal 5/10/2026, meno di 200 giorni. Se prima
   della prima ora ci sono giorni già chiusi (campo «giornalieri» di centro/arena.py, «BTC_EUR@1d»), la media oraria
   parte dal valore della media esponenziale a 200 giorni delle chiusure giornaliere dell'ultimo giorno chiuso, e la
   regola può operare appena mascella, labbra e ATR sono pronte. Senza giorni chiusi prima della prima ora, come nella
   ricerca (ore e giorni partono insieme), la media parte dalla prima chiusura e la regola opera dalla 4.800ª ora:
   sulla storia della ricerca i pesi sono identici a quelli provati.

3. v_p1er_sol «Airone»: canale gaussiano 144 / 2 con il filtro dei mercati laterali (riga 64: efficiency ratio a 30
   giorni almeno 0,20), solana a 1 giorno (a 1 giorno la conversione «A» lascia i numeri come sono). Compra quando il
   filtro sale, la chiusura supera la banda alta e l'efficiency ratio è almeno 0,20; vende quando la chiusura scende
   sotto la banda alta. È torneo/miglioramenti3.filtro_laterali su solana.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from torneo import strategie as ST
from torneo import strategie_timeframe as STF

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIORNALIERE = STF.GIORNALIERE          # dati["BTC_EUR@1d"]: candele giornaliere chiuse
PARTENZA_ORARIE = "2026-12-15T13:00"   # dal vivo dal primo giro dopo l'ingresso (ora UTC delle candele)
PARTENZA_SOL = "2026-12-16"            # prima decisione dal vivo alla chiusura del 15/12, eseguita all'apertura del 16/12
UN_GIORNO = pd.Timedelta(days=1)

# storico fisso: gli stessi dati e lo stesso inizio della ricerca (Binance in euro col cambio EURUSD del giorno prima;
# prova dal primo dato + riscaldamento della regola + 7 giorni: ricerca/video_tutti_tf_2026-12-15/parte_esistenti)
BARRE = os.path.join(LAB, "ricerca", "tutti_i_timeframe_2026-12-15", "dati", "barre")
INIZIO_ETH = "2017-09-23"
INIZIO_BTC = "2018-03-12"
INIZIO_SOL = "2021-01-09"

# 1. RSI su ether a 4 ore
RSI_N, RSI_ALTO, RSI_BASSO = 14, 70.0, 30.0

# 2. Alligatore su bitcoin a 1 ora (conversione A: giorni x 24)
K_ORE = 24
N_MASCELLA, SP_MASCELLA = 13 * K_ORE, 8 * K_ORE
N_LABBRA, SP_LABBRA = 5 * K_ORE, 3 * K_ORE
N_MEDIA = 200 * K_ORE
N_ATR = 14 * K_ORE
MOLT_STOP = 1.5 * math.sqrt(K_ORE)

# 3. canale gaussiano con filtro dei laterali su solana
PERIODO, BANDA, N_ER, SOGLIA_ER = 144, 2.0, 30, 0.20


# ------------------------------------------------------------------------------------------------ indicatori
def _rsi(c: pd.Series, n: int = RSI_N) -> pd.Series:
    """RSI di Wilder (medie esponenziali con a = 1/n)."""
    dlt = c.diff()
    su, giu = dlt.clip(lower=0), (-dlt).clip(lower=0)
    a, b = su.ewm(alpha=1 / n, adjust=False).mean(), giu.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + a / b.replace(0, np.nan))


def _rma(x: pd.Series, n: int) -> pd.Series:
    """Media di Wilder: primo valore = media semplice dei primi n, poi a = 1/n."""
    v = x.to_numpy(dtype=float).copy()
    ok = np.flatnonzero(np.isfinite(v))
    out = pd.Series(np.nan, index=x.index)
    if len(ok) < n:
        return out
    p0 = ok[0]
    y = np.full(len(v), np.nan)
    y[p0 + n - 1] = v[p0:p0 + n].mean()
    y[p0 + n:] = v[p0 + n:]
    return pd.Series(y, index=x.index).ewm(alpha=1 / n, adjust=False, ignore_na=True).mean().where(
        np.arange(len(v)) >= p0 + n - 1)


def _atr(d: pd.DataFrame, n: int) -> pd.Series:
    """ATR come media semplice del true range."""
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


# ------------------------------------------------------------------------------------------------ 1. RSI su ether a 4 ore
def calcola_rsi(dati: dict, m: str = "ETH_EUR") -> pd.DataFrame:
    """Una riga per candela da 4 ore chiusa: RSI, peso deciso e perché."""
    q = STF.candele_4h(dati[m])
    c = q["close"].astype(float)
    r = _rsi(c).to_numpy(dtype=float)
    n = len(r)
    w = np.zeros(n)
    motivo = np.full(n, "", dtype=object)
    pos = 0
    for i in range(RSI_N + 1, n):
        if pos > 0 and r[i] < RSI_BASSO:
            pos = 0
            motivo[i] = "esce"
        if pos == 0 and r[i] > RSI_ALTO and r[i - 1] <= RSI_ALTO:
            pos = 1
            motivo[i] = "entra"
        w[i] = pos
    return pd.DataFrame({"c": c.to_numpy(), "rsi": r, "w": w, "motivo": motivo, "ultima": q["ultima"].to_numpy()},
                        index=q.index)


def rsi70_eth_4h(dati: dict, m: str = "ETH_EUR") -> pd.DataFrame:
    """Pesi sulle candele orarie: la decisione di ogni candela da 4 ore chiusa vale dall'ultima ora del blocco fino
    alla decisione dopo."""
    h = dati[m]
    r = calcola_rsi(dati, m)
    w = pd.Series(r["w"].to_numpy(dtype=float), index=pd.DatetimeIndex(r["ultima"]))
    return pd.DataFrame({m: w.reindex(h.index).ffill().fillna(0.0)}, index=h.index)


# ------------------------------------------------------------------------------------------------ 2. Alligatore su bitcoin a 1 ora
def _seme_media(dati: dict, m: str, t0: pd.Timestamp) -> float | None:
    """Media esponenziale a 200 giorni delle chiusure giornaliere dell'ultimo giorno chiuso prima dell'ora t0 (il
    giorno D chiude alle 00:00 UTC del giorno dopo); None se non c'è nessun giorno chiuso prima."""
    g = dati.get(m + GIORNALIERE)
    if g is None or len(g) == 0:
        return None
    e = g["close"].astype(float).ewm(span=200, adjust=False).mean()
    chiusi = e[g.index + UN_GIORNO <= t0]
    return float(chiusi.iloc[-1]) if len(chiusi) else None


def calcola_alligatore(dati: dict, m: str = "BTC_EUR") -> pd.DataFrame:
    """Una riga per ora chiusa: mascella, labbra, media a 200 giorni, stop, peso deciso e perché."""
    d = dati[m]
    c = d["close"].astype(float)
    mp = (d["high"] + d["low"]) / 2.0
    mascella = _rma(mp, N_MASCELLA).shift(SP_MASCELLA)
    labbra = _rma(mp, N_LABBRA).shift(SP_LABBRA)
    seme = _seme_media(dati, m, d.index[0]) if len(d) else None
    if seme is None:                    # come nella ricerca: dalla prima chiusura, operativa dalla 4.800ª ora
        e = c.ewm(span=N_MEDIA, adjust=False).mean()
        primo = N_MEDIA
    else:                               # dal vivo: continua la media giornaliera dell'ultimo giorno chiuso
        e = pd.concat([pd.Series([seme]), c.reset_index(drop=True)]).ewm(span=N_MEDIA, adjust=False).mean().iloc[1:]
        e = pd.Series(e.to_numpy(), index=c.index)
        primo = 0
    a = _atr(d, N_ATR) * MOLT_STOP
    compra = ((labbra > mascella) & (labbra.shift(1) <= mascella.shift(1))).to_numpy()
    vendi = ((labbra < mascella) & (labbra.shift(1) >= mascella.shift(1))).to_numpy()
    cc, ee, aa = c.to_numpy(), e.to_numpy(dtype=float), a.to_numpy(dtype=float)
    n = len(cc)
    w = np.zeros(n)
    stop_ora = np.full(n, np.nan)
    stop_prima = np.full(n, np.nan)
    motivo = np.full(n, "", dtype=object)
    pos, stop = 0, 0.0
    for i in range(primo, n):
        if pos > 0:
            stop_prima[i] = stop
            if cc[i] < stop or vendi[i]:
                motivo[i] = "stop" if cc[i] < stop else "incrocio"
                pos = 0
        if pos == 0 and compra[i] and cc[i] > ee[i] and np.isfinite(aa[i]):
            pos, stop = 1, cc[i] - aa[i]
            motivo[i] = "entra"
        w[i] = pos
        if pos > 0:
            stop_ora[i] = stop
    return pd.DataFrame({"c": cc, "mascella": mascella.to_numpy(), "labbra": labbra.to_numpy(), "e200": ee,
                         "compra": compra, "stop": stop_ora, "stop_prima": stop_prima, "w": w, "motivo": motivo,
                         "pronta": np.arange(n) >= primo}, index=d.index)


def alligatore_1h(dati: dict, m: str = "BTC_EUR") -> pd.DataFrame:
    r = calcola_alligatore(dati, m)
    return pd.DataFrame({m: r["w"].to_numpy(dtype=float)}, index=r.index)


# ------------------------------------------------------------------------------------------------ 3. canale con filtro su solana
def calcola_p1er(dati: dict, m: str = "SOL_EUR") -> pd.DataFrame:
    """Una riga per giorno chiuso: banda alta, filtro, efficiency ratio, peso deciso."""
    d = dati[m]
    x = ST.canale_gaussiano(dati, m, periodo=PERIODO, molt=BANDA, livelli=True)
    c = d["close"]
    er = (c - c.shift(N_ER)).abs() / c.diff().abs().rolling(N_ER).sum()
    with np.errstate(invalid="ignore"):
        entra = ((x["sale"] > 0) & (c > x["banda_alta"]) & (er >= SOGLIA_ER)).to_numpy()
        esci = (c < x["banda_alta"]).to_numpy()
    w = ST.stato(entra, esci)
    w[~np.isfinite(x["filtro"].to_numpy())] = 0.0
    return pd.DataFrame({"c": c.to_numpy(dtype=float), "banda_alta": x["banda_alta"].to_numpy(dtype=float),
                         "sale": x["sale"].to_numpy(), "er": er.to_numpy(dtype=float), "w": np.asarray(w, dtype=float)},
                        index=d.index)


def p1er_sol(dati: dict, m: str = "SOL_EUR") -> pd.DataFrame:
    r = calcola_p1er(dati, m)
    return pd.DataFrame({m: r["w"].to_numpy()}, index=r.index)


# ------------------------------------------------------------------------------------------------ spiegazioni
def _e(x: float) -> str:
    """Euro all'italiana: 41.790 sopra i 1.000, 52,37 sotto."""
    if x is None or not np.isfinite(x):
        return "n.d."
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", ".")
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _frase_rsi(r) -> str:
    v = r["rsi"]
    if not np.isfinite(v):
        return "non ci sono ancora abbastanza candele da 4 ore per l'RSI: resta fuori"
    base = f"ether ha chiuso la candela da 4 ore a {_e(r['c'])} € con l'RSI a {v:.0f}"
    if r["motivo"] == "entra":
        return f"{base}: è salito sopra 70, la spinta è forte e compra"
    if r["motivo"] == "esce":
        return f"{base}: è sceso sotto 30, la spinta è finita e vende"
    if r["w"] > 0:
        return f"{base}: resta dentro finché l'RSI non scende sotto 30"
    return f"{base}: resta fuori finché l'RSI non sale sopra 70"


def _serve_rsi(r) -> str:
    if not np.isfinite(r["rsi"]):
        return "Aspetta abbastanza candele da 4 ore per l'RSI."
    if r["w"] > 0:
        return f"Vende se l'RSI di una candela da 4 ore scende sotto 30 (ora è a {r['rsi']:.0f})."
    return f"Compra se l'RSI di una candela da 4 ore sale sopra 70 (ora è a {r['rsi']:.0f})."


def _frase_alligatore(r) -> str:
    lab, mas, e = r["labbra"], r["mascella"], r["e200"]
    if not (np.isfinite(lab) and np.isfinite(mas)) or not r["pronta"]:
        return "le medie dell'Alligatore non sono ancora pronte: resta fuori"
    base = f"bitcoin ha chiuso l'ora a {_e(r['c'])} €"
    medie = f"labbra (media di 5 giorni) a {_e(lab)} €, mascella (media di 13 giorni) a {_e(mas)} €"
    if r["motivo"] == "entra":
        return (f"{base}: le labbra (media di 5 giorni, {_e(lab)} €) incrociano sopra la mascella (media di 13 giorni, "
                f"{_e(mas)} €) e bitcoin è sopra la media a 200 giorni ({_e(e)} €): compra, stop a {_e(r['stop'])} €")
    if r["motivo"] == "stop":
        return f"{base}, sotto lo stop ({_e(r['stop_prima'])} €): vende"
    if r["motivo"] == "incrocio":
        return f"{base}: le labbra ({_e(lab)} €) scendono sotto la mascella ({_e(mas)} €), la salita è finita e vende"
    if r["w"] > 0:
        return f"{base}: resta long ({medie}); esce se le labbra scendono sotto la mascella o sotto lo stop a {_e(r['stop'])} €"
    if r["compra"]:
        return (f"{base}: le labbra incrociano sopra la mascella ma bitcoin è sotto la media a 200 giorni "
                f"({_e(e)} €): resta fuori")
    if lab > mas:
        return f"{base}: {medie}; le labbra sono già sopra senza un incrocio nuovo, resta fuori"
    return f"{base}: {medie}; le labbra sono sotto la mascella, resta fuori"


def _serve_alligatore(r) -> str:
    if not (np.isfinite(r["labbra"]) and np.isfinite(r["mascella"])) or not r["pronta"]:
        return "Aspetta che le medie dell'Alligatore siano pronte."
    if r["w"] > 0:
        return (f"Vende se le labbra (ora {_e(r['labbra'])} €) scendono sotto la mascella ({_e(r['mascella'])} €) "
                f"o se un'ora chiude sotto lo stop a {_e(r['stop'])} €.")
    return (f"Compra quando le labbra (ora {_e(r['labbra'])} €) incrociano sopra la mascella ({_e(r['mascella'])} €) "
            f"con bitcoin sopra la media a 200 giorni ({_e(r['e200'])} €).")


def _frase_p1er(r, prima) -> str:
    b, er = r["banda_alta"], r["er"]
    if not np.isfinite(b):
        return "il canale gaussiano non è ancora pronto: resta fuori"
    base = f"solana ha chiuso a {_e(r['c'])} €"
    filtro = "in salita" if r["sale"] > 0 else "in discesa"
    er_t = f"{er:.2f}".replace(".", ",") if np.isfinite(er) else "n.d."
    if r["w"] > 0 and prima <= 0:
        return (f"{base}, sopra la banda alta del canale gaussiano ({_e(b)} €), con il filtro in salita e "
                f"l'efficiency ratio a {er_t} (almeno 0,20, il mercato non è laterale): compra")
    if r["w"] <= 0 and prima > 0:
        return f"{base}, sotto la banda alta del canale gaussiano ({_e(b)} €): vende"
    if r["w"] > 0:
        return f"{base}, sopra la banda alta ({_e(b)} €): resta dentro; esce se chiude sotto la banda alta"
    if r["c"] <= b:
        return f"{base}, sotto la banda alta del canale gaussiano ({_e(b)} €): resta fuori"
    if r["sale"] <= 0:
        return f"{base}, sopra la banda alta ({_e(b)} €) ma con il filtro del canale {filtro}: resta fuori"
    return (f"{base}, sopra la banda alta ({_e(b)} €) ma l'efficiency ratio è a {er_t}, sotto 0,20: mercato "
            "laterale, resta fuori")


def _serve_p1er(r) -> str:
    if not np.isfinite(r["banda_alta"]):
        return "Aspetta che il canale gaussiano sia pronto."
    er_t = f"{r['er']:.2f}".replace(".", ",") if np.isfinite(r["er"]) else "n.d."
    if r["w"] > 0:
        return f"Vende se solana chiude sotto la banda alta del canale (ora {_e(r['banda_alta'])} €)."
    return (f"Compra se solana chiude sopra la banda alta del canale ({_e(r['banda_alta'])} €) con il filtro in salita "
            f"e l'efficiency ratio ad almeno 0,20 (ora {er_t}).")


def spiega(sid: str, dati: dict, idx) -> tuple[list, str]:
    """Per centro/motivi.spiega: una frase per ogni candela di idx (la decisione in vigore) e cosa serve per la
    prossima mossa."""
    idx = pd.DatetimeIndex(idx)
    if sid == "v_rsi70_eth_4h":
        r = calcola_rsi(dati, "ETH_EUR")
        if len(r) == 0:
            return ["non ci sono ancora candele da 4 ore chiuse: resta fuori"] * len(idx), ""
        frasi_b = [_frase_rsi(x) for x in r.to_dict("records")]
        fine = pd.Series(np.arange(len(r)), index=pd.DatetimeIndex(r["ultima"]))
        j = fine.reindex(idx, method="ffill").to_numpy()
        frasi = ["la prima candela da 4 ore non è ancora chiusa: resta fuori" if not np.isfinite(x) else frasi_b[int(x)]
                 for x in j]
        return frasi, _serve_rsi(r.iloc[-1])
    if sid == "v_alligator_1h":
        r = calcola_alligatore(dati, "BTC_EUR")
        rr = r.reindex(idx)
        frasi = [_frase_alligatore(x) if np.isfinite(x["c"]) else "ora senza candela: niente da decidere"
                 for x in rr.to_dict("records")]
        return frasi, _serve_alligatore(r.iloc[-1])
    if sid == "v_p1er_sol":
        r = calcola_p1er(dati, "SOL_EUR")
        prima = np.r_[0.0, r["w"].to_numpy()[:-1]]
        frasi_g = pd.Series([_frase_p1er(x, p) for x, p in zip(r.to_dict("records"), prima)], index=r.index)
        frasi = list(frasi_g.reindex(idx).fillna("giorno senza candela: niente da decidere"))
        return frasi, _serve_p1er(r.iloc[-1])
    return ["regola senza spiegazione automatica"] * len(idx), ""


PER_ID = {"v_rsi70_eth_4h": rsi70_eth_4h, "v_alligator_1h": alligatore_1h, "v_p1er_sol": p1er_sol}


# ------------------------------------------------------------------------------------------------ storico fisso
def _barre(nome: str) -> pd.DataFrame:
    df = pd.read_pickle(os.path.join(BARRE, nome + ".pkl"))
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df.index.name = "tempo"
    return df


def storia_eth_4h() -> tuple[dict, str]:
    """Dati e inizio dello storico fisso di v_rsi70_eth_4h: ether a 1 ora della ricerca (dal 17/8/2017)."""
    return {"ETH_EUR": _barre("ETH_1h")}, INIZIO_ETH


def storia_btc_1h() -> tuple[dict, str]:
    """Dati e inizio dello storico fisso di v_alligator_1h: bitcoin a 1 ora della ricerca (dal 17/8/2017) e le sue
    candele giornaliere (nessun giorno chiuso prima della prima ora: la media oraria parte come nella ricerca)."""
    return {"BTC_EUR": _barre("BTC_1h"), "BTC_EUR" + GIORNALIERE: _barre("BTC_1d")}, INIZIO_BTC


def storia_sol() -> tuple[dict, str]:
    """Dati e inizio dello storico fisso di v_p1er_sol: solana al giorno della ricerca (dall'11/8/2020)."""
    return {"SOL_EUR": _barre("SOL_1d")}, INIZIO_SOL
