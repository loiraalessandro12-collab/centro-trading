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


# ---------------------------------------------------------------- 15/12/2026: le candidate che aspettavano un sì
# Alessandro, 14/12 notte: «falle entrare tutte in gara». Ogni regola è copiata dallo script della sua prova, con i
# parametri già scelti allora (indicato accanto a ogni funzione); partenza fuori concorso il 15/12/2026. Da qui non si
# cambiano. Resoconto: ricerca/tutte_in_gara_2026-12-15/GARA_RESOCONTO.md.

def _su_cal(s: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    return s.astype(float).reindex(s.index.union(idx)).ffill().reindex(idx).fillna(0.0)


def nasdaq_dosato_volatilita(d: dict, strumento: str = "LQQ_EUR", segnale: str = "QQQ_USD", obiettivo: float = 0.20,
                             finestra: int = 21) -> pd.DataFrame:
    """Nasdaq dosato sulla volatilità (Moreira e Muir 2017). A fine mese si misura l'oscillazione del QQQ in dollari
    sugli ultimi 21 giorni di borsa (deviazione standard dei rendimenti × √252): esposizione al Nasdaq = 0,20 /
    oscillazione, al massimo 2; peso dell'ETF a leva 2 = esposizione / 2, il resto liquidità all'€STR. La dose porta la
    data di fine mese e vale dal primo giorno di borsa di LQQ uguale o successivo. Regola: ricerca/notte_2026-12-10/
    verifica/RISULTATI.md sezione 7 (variante 0,20 / 21 / senza filtro di torneo/ricerca/2026-11-18_nasdaq_volatilita.py)."""
    s = d[segnale]["close"].astype(float)
    vol = s.pct_change().rolling(finestra, min_periods=finestra).std() * np.sqrt(252)
    esp = (obiettivo / vol.resample("ME").last()).clip(upper=2.0)
    idx = d[strumento].index
    dose = esp.reindex(esp.index.union(idx)).ffill().reindex(idx) / 2.0
    W = pd.DataFrame(0.0, index=idx, columns=[strumento, "LIQ"])
    W[strumento] = dose.fillna(0.0).clip(0.0, 1.0)
    W["LIQ"] = 1.0 - W[strumento]
    return W


def stato_mayer_con_stop(d: dict, strumento: str = "BTC_EUR", n: int = 150, M: float = 2.4, k: float = 4.0,
                         rientro: int = 20) -> pd.DataFrame:
    """La macchina a stati di a2_c3_bitcoin_bolle_mayer (notte del 10/12: ricerca/notte_2026-12-10/a2_operazioni/,
    a2_regole.con_stop applicata alla regola di torneo/ricerca/2026-12-07_bitcoin_bolle_mayer.py con n=150, M=2,4 e
    k=4). Base = «bitcoin senza le bolle» (chiusura sopra la media a 150 e multiplo di Mayer sotto 2,4). Mentre si è
    dentro, se la chiusura scende sotto la chiusura più alta dall'entrata meno 4 × ATR20 in chiusura (media di
    |chiusura − chiusura di ieri| su 20 giorni) si esce; si rientra solo se la base è ancora accesa E la chiusura supera
    il massimo delle 20 chiusure prima, oppure dopo che la base si è spenta e riaccesa. Restituisce, giorno per giorno:
    base, dentro, fermo (fermato dallo stop), picco, livello dello stop, massimo delle 20 chiusure prima."""
    c = d[strumento]["close"].astype(float)
    base = ((c > c.rolling(n).mean()) & ((c / c.rolling(200).mean()) < M)).to_numpy()
    a = c.diff().abs().rolling(20).mean().to_numpy()
    cv = c.to_numpy()
    alto_prec = c.shift(1).rolling(rientro).max().to_numpy()
    out = np.zeros(len(c), dtype=bool)
    ferm = np.zeros(len(c), dtype=bool)
    picchi = np.full(len(c), np.nan)
    dentro, fermo, picco = False, False, np.nan
    for i in range(len(c)):
        if not base[i]:
            dentro, fermo, picco = False, False, np.nan
        elif fermo:
            if alto_prec[i] == alto_prec[i] and cv[i] > alto_prec[i]:
                fermo = False
                dentro, picco = True, cv[i]
        else:
            if not dentro:
                dentro, picco = True, cv[i]
            picco = max(picco, cv[i])
            if a[i] == a[i] and cv[i] < picco - k * a[i]:
                dentro, fermo = False, True
        out[i], ferm[i], picchi[i] = dentro, fermo, picco
    return pd.DataFrame({"base": base, "dentro": out, "fermo": ferm, "picco": picchi,
                         "stop": picchi - k * a, "alto20": alto_prec, "c": cv, "m150": c.rolling(n).mean().to_numpy(),
                         "mult": (c / c.rolling(200).mean()).to_numpy()}, index=c.index)


def bitcoin_senza_bolle_con_stop(d: dict, strumento: str = "BTC_EUR") -> pd.DataFrame:
    """Bitcoin senza le bolle + stop che segue il prezzo (a2_c3, vedi stato_mayer_con_stop): bitcoin quando la macchina
    è dentro, altrimenti liquidità all'€STR."""
    x = stato_mayer_con_stop(d, strumento)
    dentro = x["dentro"].astype(float)
    return pd.DataFrame({strumento: dentro, "LIQ": 1.0 - dentro}, index=x.index)


def stato_donchian_chandelier(d: dict, m: str = "ETH_EUR") -> pd.DataFrame:
    """R1 di TradeIQ (Donchian 20 + EMA 200) solo long con uscita Chandelier: copia di donchian(d, "L", "chandelier")
    in ricerca/tutti_i_video_2026-12-06/tv_giornaliere.py (prova G03 del 6/12). Entra se la chiusura supera il massimo
    delle 20 candele prima ed è sopra la media esponenziale a 200; stop iniziale 1,5 ATR(14) dalla chiusura del
    segnale; esce se la chiusura scende sotto lo stop o sotto il Chandelier (massimo delle ultime 22 candele − 3 ATR(22)).
    ATR = media semplice del vero intervallo. Restituisce posizione, stop iniziale, livelli del canale e Chandelier."""
    x = d[m]
    c, h, l = x["close"].to_numpy(dtype=float), x["high"], x["low"]
    hi20 = h.rolling(20).max().shift().to_numpy()
    e200 = x["close"].ewm(span=200, adjust=False).mean().to_numpy()
    a14 = _atr(x, 14).to_numpy()
    ch_l = (h.rolling(22).max() - 3 * _atr(x, 22)).to_numpy()
    p = np.zeros(len(c))
    stops = np.full(len(c), np.nan)
    pos, stop = 0, 0.0
    for i in range(200, len(c)):
        if pos > 0 and (c[i] < stop or c[i] < ch_l[i]):
            pos = 0
        if pos == 0 and c[i] > hi20[i] and c[i] > e200[i]:
            pos, stop = 1, c[i] - 1.5 * a14[i]
        p[i] = pos
        stops[i] = stop if pos else np.nan
    return pd.DataFrame({"pos": p, "stop": stops, "hi20": hi20, "e200": e200, "chandelier": ch_l, "c": c}, index=x.index)


def eth_donchian_chandelier(d: dict, m: str = "ETH_EUR") -> pd.DataFrame:
    """Ether solo long con R1 + uscita Chandelier (vedi stato_donchian_chandelier): 1 = tutto ether, 0 = euro."""
    return pd.DataFrame({m: stato_donchian_chandelier(d, m)["pos"]}, index=d[m].index)


def _rsi(c: pd.Series, n: int = 2) -> pd.Series:
    x = c.diff()
    su = x.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    giu = (-x.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + su / giu.replace(0, np.nan))


def stato_filtro_piu_ribassi(d: dict, strumento: str = "LQQ_EUR", segnale: str = "QQQ_USD", n: int = 150,
                             soglia: float = 20) -> pd.DataFrame:
    """nasdaq2_filtro_piu_ribassi (ricerca del 5/12: torneo/ricerca/2026-12-05_nasdaq2_filtro_piu_ribassi.py, variante
    scelta soglia 20, quota 1, uscita «chiusura sopra la media a 5»), portata da QLD a LQQ come chiedeva la CODA: anche
    l'RSI a 2 giorni e la media a 5 si calcolano su LQQ. Filtro acceso (QQQ in dollari sopra la media a 150 giorni di
    borsa): tutto in LQQ. Filtro spento: LQQ solo dopo un ribasso breve (RSI a 2 giorni sotto 20), fino a una chiusura
    sopra la media a 5 giorni; il resto del tempo liquidità all'€STR."""
    s = d[segnale]["close"].astype(float)
    media = s.rolling(n, min_periods=n).mean()
    idx = d[strumento].index
    acceso = _su_cal(((s > media) & media.notna()).astype(float), idx) > 0.5
    c = d[strumento]["close"].astype(float)
    r = _rsi(c, 2)
    m5 = c.rolling(5).mean()
    entra, esci = (r < soglia).to_numpy(), (c > m5).to_numpy()
    dentro = np.zeros(len(c), dtype=bool)
    stato = False
    for i in range(len(c)):
        if not stato and entra[i]:
            stato = True
        elif stato and esci[i]:
            stato = False
        dentro[i] = stato
    rib = _su_cal(pd.Series(dentro, index=c.index).astype(float), idx) > 0.5
    return pd.DataFrame({"acceso": acceso, "ribasso": rib, "rsi2": r.reindex(idx), "m5": m5.reindex(idx),
                         "c": c.reindex(idx), "q": _su_cal(s, idx), "m150": media.reindex(media.index.union(idx)).ffill().reindex(idx)},
                        index=idx)


def nasdaq_filtro_piu_ribassi(d: dict, strumento: str = "LQQ_EUR", quota: float = 1.0) -> pd.DataFrame:
    x = stato_filtro_piu_ribassi(d, strumento)
    W = pd.DataFrame(0.0, index=x.index, columns=[strumento, "LIQ"])
    W.loc[x["acceso"], strumento] = 1.0
    W.loc[(~x["acceso"]) & x["ribasso"], strumento] = quota
    W["LIQ"] = 1.0 - W[strumento]
    return W


PESI_M2 = {"P1": 0.2795, "P2": 0.5627, "P3": 0.1578}    # ricerca/notte_2026-12-10/a4_miscele/pesi_preregistrati.json


def miscela_m2_eseguibile(d: dict) -> pd.DataFrame:
    """La miscela M2 della notte del 10/12 (a4_miscele: 27,95% Nasdaq ×2 con filtro, 56,27% banda di rumore sul Nasdaq
    dentro la giornata, 15,78% bitcoin senza le bolle) nella versione più vicina che la gara sa eseguire: la banda di
    rumore lavora a candele di 5 minuti su un CFD e qui non si può, quindi la sua quota resta in liquidità all'€STR.
    Le altre due gambe hanno le regole esatte di «nasdaq2» e «btc_mayer», con i pesi di M2; calendario del bitcoin
    (nel fine settimana l'ETF tiene il peso del venerdì)."""
    from torneo import strategie_ricerca as SR
    idx = d["BTC_EUR"].index
    nq = SR.nasdaq_leva_filtro(d)
    nq = nq.reindex(nq.index.union(idx)).ffill().reindex(idx).fillna(0.0)
    bt = SR.bitcoin_senza_bolle(d)["BTC_EUR"].reindex(idx).fillna(0.0)
    W = pd.DataFrame({"BTC_EUR": PESI_M2["P3"] * bt, "LQQ_EUR": PESI_M2["P1"] * nq["LQQ_EUR"], "QQQ_USD": 0.0}, index=idx)
    W["LIQ"] = 1.0 - W["BTC_EUR"] - W["LQQ_EUR"]
    return W[["BTC_EUR", "LQQ_EUR", "LIQ", "QQQ_USD"]]


# Tartaruga sistema 2 solo lunga sul paniere lungo (tema 21, ricerca dell'11/12: torneo/ricerca/2026-12-11_tartaruga_paniere.py)
PANIERE_INDICI = ["IXIC_USD", "N225_JPY", "GDAXI_EUR", "FCHI_EUR", "AEX_EUR", "BFX_EUR", "HSI_HKD"]
PANIERE_METALLI = ["GLD_USD", "SLV_USD"]
PAR_TARTARUGA = {"entrata": 55, "uscita": 20, "periodo_N": 20, "rischio": 0.01, "stop_N": 2.0, "passo_N": 0.5,
                 "unita_max": 4, "tetto": 4.0}


def stato_tartaruga2(c: pd.Series, p: dict = PAR_TARTARUGA) -> pd.DataFrame:
    """Copia di tartaruga() della prova dell'11/12: entra sopra il massimo delle 55 chiusure prima, esce sotto il minimo
    delle 20 chiusure prima o allo stop a 2N (N = media a 20 giorni di |chiusura − chiusura di ieri|); ogni unità rischia
    l'1% su un movimento di N, si aggiunge un'unità ogni ½N di salita fino a 4 (peso massimo 4 sul conto del mercato).
    Restituisce peso, unità, stop e i due livelli del canale."""
    C = c.to_numpy(dtype=float)
    N = c.diff().abs().rolling(p["periodo_N"]).mean().to_numpy()
    alto = c.rolling(p["entrata"]).max().shift(1).to_numpy()
    basso = c.rolling(p["uscita"]).min().shift(1).to_numpy()
    pos, nu, st = np.zeros(len(C)), np.zeros(len(C)), np.full(len(C), np.nan)
    unita, ultimo, Nl, stop, dentro = [], np.nan, np.nan, np.nan, False
    for i in range(len(C)):
        if np.isnan(alto[i]) or np.isnan(basso[i]) or np.isnan(N[i]) or N[i] <= 0:
            continue
        x = C[i]
        if dentro and (x < basso[i] or x <= stop):
            dentro, unita = False, []
        if not dentro and x > alto[i]:
            dentro, Nl, ultimo = True, N[i], x
            unita = [p["rischio"] * x / Nl]
            stop = x - p["stop_N"] * Nl
        if dentro:
            while len(unita) < p["unita_max"] and x >= ultimo + p["passo_N"] * Nl:
                ultimo += p["passo_N"] * Nl
                unita.append(p["rischio"] * x / Nl)
                stop = ultimo - p["stop_N"] * Nl
            pos[i] = min(sum(unita), p["tetto"])
            nu[i], st[i] = len(unita), stop
    return pd.DataFrame({"peso": pos, "unita": nu, "stop": st, "alto55": alto, "basso20": basso, "c": C}, index=c.index)


def tartaruga_paniere(d: dict, p: dict = PAR_TARTARUGA) -> pd.DataFrame:
    """Tartaruga 2 solo lunga su 7 indici e oro e argento come CFD (prezzi nella valuta del mercato: il CFD guadagna la
    variazione del prezzo sul valore investito). Metà del conto agli indici e metà ai metalli, divisa in parti uguali
    fra i mercati attivi (60 giorni dopo il primo prezzo); il conto resta in liquidità all'€STR (peso 1 su LIQ: col
    CFD si versa solo il margine). Calendario di tutti i giorni, come nella prova."""
    mercati = PANIERE_INDICI + PANIERE_METALLI
    idx = pd.date_range(min(d[m].index[0] for m in mercati), max(d[m].index[-1] for m in mercati), freq="D")
    W = pd.DataFrame(0.0, index=idx, columns=mercati + ["LIQ"])
    attivo = pd.DataFrame(False, index=idx, columns=mercati)
    grezzi = {}
    for m in mercati:
        grezzi[m] = _su_cal(stato_tartaruga2(d[m]["close"].astype(float), p)["peso"], idx)
        attivo[m] = idx >= d[m].index[0] + pd.Timedelta(days=60)
    n_ind = attivo[PANIERE_INDICI].sum(axis=1)
    n_met = attivo[PANIERE_METALLI].sum(axis=1)
    classi = (n_ind > 0).astype(float) + (n_met > 0).astype(float)
    for m in PANIERE_INDICI:
        W[m] = np.where(attivo[m], grezzi[m] / n_ind.replace(0, np.nan) / classi, 0.0)
    for m in PANIERE_METALLI:
        W[m] = np.where(attivo[m], grezzi[m] / n_met.replace(0, np.nan) / classi, 0.0)
    W["LIQ"] = 1.0
    return W.fillna(0.0)
