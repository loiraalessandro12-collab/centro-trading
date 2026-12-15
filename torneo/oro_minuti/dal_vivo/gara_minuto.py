"""Gara al minuto dell'oro, con SOLDI FINTI, in due gruppi:
- «servono i minuti»: le strategie a 1, 3, 5 e 15 minuti (e le aperture di New York e del COMEX a 1 ora) che il
  motore della gara oraria (centro/arena.py) non sa far girare;
- «ore sui minuti»: le strategie a 1 ora e 4 ore che la gara oraria fa già girare sulle candele orarie, qui eseguite
  sui minuti come nell'esame (stop e obiettivi controllati dentro l'ora).

Prezzi dal vivo: Kraken PAXG/USD a 1 minuto (pubblico, senza chiave). Storico iniziale per gli indicatori: Binance
PAXG/USDT a 1 minuto, scaricato una volta sola dal PC. Le operazioni si fanno con le stesse funzioni della prova
sull'oro (torneo/oro_minuti/strategie.py) e con lo stesso motore (motore.esegui): stop e obiettivi controllati minuto
per minuto, caso peggiore, spread 0,30 $ per oncia e swap alle 23:00 di Roma, rischio 1% a operazione.

Uso (dalla cartella TRADING LAB):
    python torneo/oro_minuti/dal_vivo/gara_minuto.py                 una richiesta a Kraken e conti rifatti
    python torneo/oro_minuti/dal_vivo/gara_minuto.py --solo-calcolo  conti rifatti senza scaricare
    python torneo/oro_minuti/dal_vivo/gara_minuto.py --prova         le prove (dal vivo = prova, futuro, orari...)
                                                     --prova-quali paxg,ore,controllo   solo alcune prove
    python torneo/oro_minuti/dal_vivo/gara_minuto.py --inizializza   storico iniziale (una volta sola, dal PC)
    python torneo/oro_minuti/dal_vivo/gara_minuto.py --aggiorna-varianti   prende le varianti nuove di in_gara.json

Nessuna strategia garantisce un guadagno: è una simulazione con soldi finti.
"""
from __future__ import annotations

import argparse
import dataclasses
import io
import json
import os
import random
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True           # niente __pycache__ dentro torneo/oro_minuti (i moduli della prova non si toccano)
QUI = os.path.dirname(os.path.abspath(__file__))
ORO = os.path.dirname(QUI)
if not sys.path or sys.path[0] != ORO:
    sys.path.insert(0, ORO)              # prima di tutto: nel repo c'è anche un vecchio torneo/motore.py da non prendere
import dati as D          # noqa: E402
import motore as Mo       # noqa: E402
import strategie as S     # noqa: E402

for _m in (D, Mo, S):
    if os.path.dirname(os.path.abspath(_m.__file__)) != ORO:
        raise SystemExit(f"{_m.__name__} preso da {_m.__file__}: deve essere quello di torneo/oro_minuti")
if "t" not in Mo._ROLL:
    # Swap: il motore della prova prepara i passaggi delle 23:00 di Roma fino al 2027. Qui li prepariamo fino al 2040
    # (solo in memoria, motore.py non cambia): stessi numeri prima del 2028, e la gara non perde lo swap dopo.
    _t, _p = D.rollover(pd.Timestamp("2011-01-01").value, pd.Timestamp("2040-12-31").value)
    Mo._ROLL["t"], Mo._ROLL["cum"] = _t, np.r_[0.0, np.cumsum(_p)]

FILE_DATI = "PAXGUSD_1m.csv"
FILE_OPERAZIONI = "operazioni.csv"
FILE_STATO = "stato.json"
FILE_IMPOSTAZIONI = "impostazioni.json"
FILE_IN_GARA = os.path.join(ORO, "in_gara.json")
FILE_RISULTATI = os.path.join(D.LAB, "ricerca", "oro_tutte_in_gara_2026-12-15", "risultati.csv")

URL_KRAKEN = "https://api.kraken.com/0/public/OHLC?pair=PAXGUSD&interval=1&since={since}"
URL_BINANCE = "https://api.binance.com/api/v3/klines?symbol=PAXGUSDT&interval=1m&startTime={inizio}&limit=1000"
AGENTE = "gara-minuto-oro/1.0 (dati di mercato pubblici, soldi finti)"

MIN = D.MIN
FMT = "%Y-%m-%d %H:%M"
GIORNI_STORICO = 45
NOME_TF = {1: "1m", 3: "3m", 5: "5m", 15: "15m", 60: "1h", 240: "4h"}
PREZZI = ["open", "high", "low", "close", "volume"]

# I due gruppi della gara (stessa partenza, 100 € finti per combinazione)
GRUPPI = {
    "servono_minuti": {
        "nome": "servono i minuti",
        "descrizione": ("1, 3, 5 e 15 minuti, più le aperture di New York e del COMEX a 1 ora: la gara oraria "
                        "(centro/arena.py) non le sa far girare")},
    "ore_sui_minuti": {
        "nome": "ore sui minuti",
        "descrizione": ("1 ora e 4 ore che la gara di BOT TRADING fa già girare sulle candele orarie di PAXG/EUR; qui "
                        "sono eseguite sui minuti come nell'esame: stop e obiettivi controllati minuto per minuto "
                        "dentro l'ora")},
}
ORDINE_GRUPPI = list(GRUPPI)
COMBINAZIONI_DA = ("torneo/oro_minuti/in_gara.json con la variante scelta dalla prova: motore_gara_attuale = false "
                   "(gruppo servono_minuti) e motore_gara_attuale = true a 1 ora e 4 ore (gruppo ore_sui_minuti); "
                   "le giornaliere no")

# Candele chiuse che servono prima che una strategia possa decidere la prima entrata (dal codice di strategie.py e
# dati.py: ema, atr, massimo_prima e minimo_prima vogliono la serie piena, min_periods = n).
# strategia → (che cosa serve, quante candele chiuse, timeframe in minuti: None = quello della combinazione,
# "bias" = quello della candela del bias del TTFM). La struttura si conta a parte (servono due massimi e due minimi
# di swing confermati); le strategie che non sono qui non hanno indicatori lunghi.
STORICO_CHE_SERVE = {
    "donchian": ("EMA 200: servono 200 candele del suo timeframe", 200, None),
    "ema_incrocio": ("EMA 200: servono 200 candele del suo timeframe", 200, None),
    "tartarughe": ("massimo e minimo delle 20 candele prima e ATR 20", 20, None),
    "candele_atr": ("ATR 14 della candela prima", 15, None),
    "vwap_ema9": ("ATR 14", 14, None),
    "banda_rumore": ("movimento medio degli stessi minuti nei 14 giorni prima", 15, 1440),
    "salto_lunedi": ("ATR 14 delle candele giornaliere", 14, 1440),
    "volume_profile": ("profilo del volume del giorno prima", 1, 1440),
    "ttfm": ("bias dalle due candele prima di quella del bias", 2, "bias"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================================================ tempi e testi
def ns(x) -> int:
    return int(pd.Timestamp(x).as_unit("ns").value)


def indice_ns(valori) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.asarray(valori, dtype=np.int64).astype("datetime64[ns]"))


def utc_txt(t: int) -> str:
    return pd.Timestamp(int(t)).strftime(FMT)


def roma_txt(t: int) -> str:
    return D.roma(np.array([int(t)], np.int64))[0].strftime(FMT)


def pct_txt(x, segno=True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return (f"{x * 100:+.1f}%" if segno else f"{x * 100:.1f}%").replace(".", ",")


def _num(x, n=3) -> str:
    """Numero come testo stabile (stesso testo a ogni giro): arrotondato a n decimali, vuoto se manca."""
    if x is None:
        return ""
    x = float(x)
    if not np.isfinite(x):
        return ""
    r = round(x, n)
    return repr(0.0 if r == 0 else r)


def _pulisci(x):
    """Per il JSON: niente NaN, niente tipi numpy."""
    if isinstance(x, dict):
        return {k: _pulisci(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_pulisci(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def scrivi_testo(f: str, testo: str):
    """Scrittura sicura: prima un file temporaneo nella stessa cartella, poi lo scambio."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(f), prefix=".tmp_", suffix="_" + os.path.basename(f))
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as h:
        h.write(testo)
    os.replace(tmp, f)


def scrivi_json(f: str, obj):
    scrivi_testo(f, json.dumps(_pulisci(obj), ensure_ascii=False, indent=1) + "\n")


def leggi_json(f: str):
    if not os.path.exists(f):
        return None
    with open(f, encoding="utf-8") as h:
        return json.load(h)


# ================================================================================================ orari dell'XAUUSD
# Come nei minuti Dukascopy della prova (controllato su 2020-2026): l'orologio è quello di New York.
# Settimana dalla domenica alle 18:00 al venerdì alle 17:00 di New York; pausa ogni giorno 17:00-18:00 di New York
# (= 23:00-24:00 di Roma quasi tutto l'anno; 22:00-23:00 nelle settimane in cui USA ed Europa cambiano l'ora in giorni
# diversi). Feste: chiuso il Venerdì santo, Natale e Capodanno (giorni osservati); chiusura anticipata alle 13:45 la
# vigilia di Natale, alle 14:45 il giorno dopo il Ringraziamento, alle 14:30 nelle feste USA (Martin Luther King,
# Presidenti, Memorial Day, Juneteenth, 4 luglio, Labor Day, Ringraziamento); si riapre alle 18:00 di New York.
def _pasqua(anno: int) -> pd.Timestamp:
    a, b, c = anno % 19, anno // 100, anno % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    return pd.Timestamp(anno, (h + l - 7 * m + 114) // 31, ((h + l - 7 * m + 114) % 31) + 1)


def _ennesimo(anno: int, mese: int, dow: int, n: int) -> pd.Timestamp:
    """n-esimo giorno 'dow' (0 = lunedì) del mese; n = -1 → l'ultimo."""
    if n > 0:
        d = pd.Timestamp(anno, mese, 1)
        return d + pd.Timedelta(days=(dow - d.dayofweek) % 7 + 7 * (n - 1))
    d = pd.Timestamp(anno, mese, 1) + pd.offsets.MonthEnd(0)
    return d - pd.Timedelta(days=(d.dayofweek - dow) % 7)


def _osservato(d: pd.Timestamp) -> pd.Timestamp:
    if d.dayofweek == 5:
        return d - pd.Timedelta(days=1)
    if d.dayofweek == 6:
        return d + pd.Timedelta(days=1)
    return d


def feste_anno(anno: int) -> list[tuple[pd.Timestamp, str, int]]:
    """(giorno, 'intera' o 'anticipata', minuto di New York della chiusura anticipata)."""
    uno = pd.Timedelta(days=1)
    out = [(_pasqua(anno) - 2 * uno, "intera", 0), (_osservato(pd.Timestamp(anno, 12, 25)), "intera", 0)]
    cap = pd.Timestamp(anno, 1, 1)
    if cap.dayofweek == 6:
        out.append((cap + uno, "intera", 0))
    elif cap.dayofweek < 5:
        out.append((cap, "intera", 0))                 # di sabato nessuna chiusura (il 31/12 si lavora)
    vigilia = pd.Timestamp(anno, 12, 24)
    if vigilia.dayofweek <= 3:
        out.append((vigilia, "anticipata", 13 * 60 + 45))
    ringraziamento = _ennesimo(anno, 11, 3, 4)
    usa = [_ennesimo(anno, 1, 0, 3), _ennesimo(anno, 2, 0, 3), _ennesimo(anno, 5, 0, -1),
           _osservato(pd.Timestamp(anno, 7, 4)), _ennesimo(anno, 9, 0, 1), ringraziamento]
    if anno >= 2022:
        usa.append(_osservato(pd.Timestamp(anno, 6, 19)))
    out += [(g, "anticipata", 14 * 60 + 30) for g in usa]
    out.append((ringraziamento + uno, "anticipata", 14 * 60 + 45))     # 2024 e 2025: 14:45 (prima 12:45-13:45)
    return out


_FESTE: dict = {}


def intervalli_feste(anno0: int, anno1: int) -> np.ndarray:
    """Intervalli chiusi [inizio, fine) in ns UTC."""
    chiave = (anno0, anno1)
    if chiave not in _FESTE:
        ini, fin = [], []
        for a in range(anno0, anno1 + 1):
            for g, tipo, minuto in feste_anno(a):
                ini.append(g - pd.Timedelta(days=1) + pd.Timedelta(hours=17) if tipo == "intera"
                           else g + pd.Timedelta(minutes=minuto))
                fin.append(g + pd.Timedelta(hours=18))

        def utc(x):
            return (pd.DatetimeIndex(x).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
                    .as_unit("ns").asi8)
        _FESTE[chiave] = np.c_[utc(ini), utc(fin)] if ini else np.zeros((0, 2), np.int64)
    return _FESTE[chiave]


def orari_xauusd(t) -> np.ndarray:
    """True per i minuti (inizio in ns UTC) in cui l'XAUUSD è aperto."""
    t = np.asarray(t, np.int64)
    if len(t) == 0:
        return np.zeros(0, bool)
    ny = indice_ns(t).tz_localize("UTC").tz_convert("America/New_York")
    m = np.asarray(ny.hour * 60 + ny.minute)
    dow = np.asarray(ny.dayofweek)
    ok = ~((m >= 17 * 60) & (m < 18 * 60))
    ok &= dow != 5
    ok &= ~((dow == 4) & (m >= 17 * 60))
    ok &= ~((dow == 6) & (m < 18 * 60))
    anni = np.asarray(ny.year)
    for a, b in intervalli_feste(int(anni.min()) - 1, int(anni.max()) + 1):
        ok &= ~((t >= a) & (t < b))
    return ok


def giorno_chiuso(giorno: pd.Timestamp) -> bool:
    """Giorno di borsa (data di calendario) senza contrattazioni: sabato, domenica o festa intera."""
    if giorno.dayofweek >= 5:
        return True
    return any(g.normalize() == giorno.normalize() and tipo == "intera" for g, tipo, _ in feste_anno(giorno.year))


def primo_giorno_intero_da(t: int) -> tuple[pd.Timestamp, int]:
    """Primo giorno di borsa che comincia (17:00 di New York del giorno prima) a t o dopo: (data, inizio ns UTC)."""
    ny = pd.Timestamp(int(t)).tz_localize("UTC").tz_convert("America/New_York")
    d = ny.tz_localize(None).normalize()
    for k in range(0, 15):
        vigilia = d + pd.Timedelta(days=k)
        inizio = int(D.t_ny(np.array([vigilia.value // D.GIORNO]), 17 * 60)[0])
        giorno = vigilia + pd.Timedelta(days=1)
        if inizio >= t and not giorno_chiuso(giorno):
            return giorno, inizio
    raise RuntimeError("nessun giorno di borsa nelle due settimane dopo " + utc_txt(t))


# ================================================================================================ dati sul disco
def dati_vuoti() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype=float) for c in PREZZI})
    df["fonte"] = pd.Series(dtype=str)
    df.index = pd.DatetimeIndex([], dtype="datetime64[ns]", name="tempo")
    return df


def leggi_dati(f: str) -> pd.DataFrame:
    if not os.path.exists(f):
        return dati_vuoti()
    df = pd.read_csv(f, dtype={"fonte": str}, keep_default_na=False)
    out = df[PREZZI].astype(float)
    out.index = pd.DatetimeIndex(pd.to_datetime(df["minuto_utc"], format=FMT)).as_unit("ns")
    out.index.name = "tempo"
    out["fonte"] = df["fonte"].astype(str).to_numpy()
    return out


def scrivi_dati(f: str, df: pd.DataFrame):
    out = pd.DataFrame({"minuto_utc": df.index.strftime(FMT)})
    for c in PREZZI:
        out[c] = df[c].to_numpy(float)
    out["fonte"] = df["fonte"].to_numpy()
    scrivi_testo(f, out.to_csv(index=False, lineterminator="\n"))


def tieni_orari(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df[orari_xauusd(df.index.asi8)]


# ================================================================================================ Kraken e Binance
def chiedi_json(url: str, tentativi: int = 1):
    """Una richiesta HTTP (GET) alla volta. Restituisce (json, intestazioni)."""
    for i in range(tentativi):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENTE, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8")), dict(r.headers)
        except urllib.error.HTTPError as e:
            if i < tentativi - 1 and e.code in (418, 429):
                time.sleep(min(int(e.headers.get("Retry-After") or 30), 120))
                continue
            if i < tentativi - 1 and e.code >= 500:
                time.sleep(5 * (i + 1))
                continue
            raise RuntimeError(f"{url.split('?')[0]} ha risposto {e.code}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if i < tentativi - 1:
                time.sleep(5 * (i + 1))
                continue
            raise RuntimeError(f"{url.split('?')[0]} non raggiungibile: {e}") from e
    raise RuntimeError("richiesta non riuscita")


def candele_kraken(js: dict) -> dict:
    """Dalla risposta OHLC di Kraken: solo le candele chiuse (fino a 'last'; l'ultima è in formazione) e con
    almeno uno scambio (i minuti senza scambi Kraken li riempie con l'ultimo prezzo: non sono prezzi veri)."""
    if js.get("error"):
        raise RuntimeError("Kraken: " + "; ".join(js["error"]))
    res = js["result"]
    last = int(res["last"])
    righe = res[[k for k in res if k != "last"][0]]
    t = np.array([int(r[0]) for r in righe], np.int64)
    chiuse = t <= last
    conta = np.array([int(r[7]) for r in righe], np.int64)
    sel = chiuse & (conta > 0)
    df = pd.DataFrame({"open": [float(r[1]) for r, s in zip(righe, sel) if s],
                       "high": [float(r[2]) for r, s in zip(righe, sel) if s],
                       "low": [float(r[3]) for r, s in zip(righe, sel) if s],
                       "close": [float(r[4]) for r, s in zip(righe, sel) if s],
                       "volume": [float(r[6]) for r, s in zip(righe, sel) if s]},
                      index=indice_ns(t[sel] * 1_000_000_000))
    df.index.name = "tempo"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["fonte"] = "kraken"
    return {"df": df, "righe": int(len(t)), "chiuse": int(chiuse.sum()), "senza_scambi": int((chiuse & (conta == 0)).sum()),
            "piu_vecchia": int(t[chiuse].min()) * 1_000_000_000 if chiuse.any() else None,
            "ultima_chiusa": int(t[chiuse].max()) * 1_000_000_000 if chiuse.any() else None}


def scarica_kraken(since_s: int) -> dict:
    js, _ = chiedi_json(URL_KRAKEN.format(since=int(since_s)), tentativi=1)       # una sola richiesta per giro
    return candele_kraken(js)


def scarica_binance(da_ms: int, a_ms: int) -> tuple[pd.DataFrame, dict]:
    """Candele da 1 minuto di Binance PAXG/USDT fra da_ms e a_ms, 1.000 per richiesta, una richiesta alla volta."""
    righe, t, n, peso_max = [], int(da_ms), 0, 0
    while t < a_ms:
        js, h = chiedi_json(URL_BINANCE.format(inizio=t), tentativi=3)
        n += 1
        peso_max = max(peso_max, int(h.get("x-mbx-used-weight-1m") or h.get("X-MBX-USED-WEIGHT-1M") or 0))
        if not js:
            break
        righe.extend(js)
        t = int(js[-1][0]) + 60_000
        if len(js) < 1000:
            break
        time.sleep(2.0 if peso_max > 3000 else 0.4)          # limite di Binance: 6.000 di peso al minuto
    a = [r for r in righe if int(r[8]) > 0 and int(r[0]) < a_ms]
    df = pd.DataFrame({"open": [float(r[1]) for r in a], "high": [float(r[2]) for r in a],
                       "low": [float(r[3]) for r in a], "close": [float(r[4]) for r in a],
                       "volume": [float(r[5]) for r in a]},
                      index=indice_ns(np.array([int(r[0]) for r in a], np.int64) * 1_000_000))
    df.index.name = "tempo"
    df = df[~df.index.duplicated()].sort_index()
    df["fonte"] = "binance"
    return df, {"richieste": n, "candele": len(righe), "senza_scambi": len(righe) - len(a), "peso_max_al_minuto": peso_max}


def differenza_prezzi(bn: pd.DataFrame, kr: pd.DataFrame) -> dict:
    """Binance PAXG/USDT meno Kraken PAXG/USD, sulle chiusure dei minuti in cui hanno scambiato tutti e due."""
    comuni = bn.index.intersection(kr.index)
    if len(comuni) == 0:
        return {"minuti_in_comune": 0}
    d = bn.loc[comuni, "close"].to_numpy() - kr.loc[comuni, "close"].to_numpy()
    rel = d / kr.loc[comuni, "close"].to_numpy()
    k = int(np.argmax(np.abs(d)))
    return {"minuti_in_comune": int(len(comuni)), "dal_utc": utc_txt(comuni[0].value), "al_utc": utc_txt(comuni[-1].value),
            "mediana_usd": round(float(np.median(d)), 3), "media_usd": round(float(np.mean(d)), 3),
            "mediana_assoluta_usd": round(float(np.median(np.abs(d))), 3),
            "massimo_assoluto_usd": round(float(np.abs(d).max()), 3), "minuto_del_massimo_utc": utc_txt(comuni[k].value),
            "mediana_pct": round(float(np.median(rel)) * 100, 4), "massimo_assoluto_pct": round(float(np.abs(rel).max()) * 100, 4),
            "nota": "differenza = chiusura Binance PAXG/USDT − chiusura Kraken PAXG/USD, stesso minuto UTC"}


# ================================================================================================ combinazioni
_CACHE_FILE: dict = {}


def _leggi_in_cache(f: str, lettore):
    if not os.path.exists(f):
        return None
    m = os.path.getmtime(f)
    if f not in _CACHE_FILE or _CACHE_FILE[f][0] != m:
        _CACHE_FILE[f] = (m, lettore(f))
    return _CACHE_FILE[f][1]


def in_gara() -> dict:
    return _leggi_in_cache(FILE_IN_GARA, leggi_json) or {"strategie": []}


def risultati_prova() -> pd.DataFrame | None:
    return _leggi_in_cache(FILE_RISULTATI, lambda f: pd.read_csv(f))


def gruppo_di(s: dict) -> str | None:
    """Gruppo di una riga di in_gara.json: «servono_minuti» se la gara oraria non la sa far girare, «ore_sui_minuti»
    per 1 ora e 4 ore che la gara oraria fa già girare; None per le giornaliere (restano alla gara di BOT TRADING)."""
    if not s.get("motore_gara_attuale"):
        return "servono_minuti"
    if int(s["tf_min"]) in (60, 240):
        return "ore_sui_minuti"
    return None


def combinazioni_da_in_gara(ig: dict) -> list[dict]:
    """Le combinazioni della gara al minuto con la variante scelta dalla prova, anche quelle che perdono (richiesta di
    Alessandro): prima il gruppo «servono i minuti», poi «ore sui minuti», ognuno nell'ordine di in_gara.json."""
    out = []
    for s in ig["strategie"]:
        gruppo = gruppo_di(s)
        if gruppo is None:
            continue
        if s["id"] not in S.PER_ID:
            raise RuntimeError(f"strategia sconosciuta in in_gara.json: {s['id']}")
        if int(s["tf_min"]) not in NOME_TF:
            raise RuntimeError(f"timeframe non previsto in in_gara.json: {s['id']} {s['timeframe']}")
        out.append({"id": f"{s['id']}_{s['timeframe']}_{s['variante']}", "gruppo": gruppo, "strategia": s["id"],
                    "nome": s["nome"], "timeframe": s["timeframe"], "tf_min": int(s["tf_min"]), "variante": s["variante"],
                    "regole": s.get("regole", ""), "servono_minuti": bool(s.get("servono_minuti")),
                    "esposizione_1x": bool(S.PER_ID[s["id"]].get("esposizione"))})
    return sorted(out, key=lambda c: ORDINE_GRUPPI.index(c["gruppo"]))


def gruppo_della(comb: dict) -> str:
    """Le impostazioni scritte prima dei gruppi non hanno il campo: erano tutte del primo gruppo."""
    return comb.get("gruppo") or "servono_minuti"


def gruppi_in_breve(combinazioni: list[dict]) -> list[dict]:
    return [{"id": g, **GRUPPI[g], "combinazioni": sum(gruppo_della(c) == g for c in combinazioni)} for g in ORDINE_GRUPPI]


def leggi_impostazioni(cartella: str) -> dict:
    imp = leggi_json(os.path.join(cartella, FILE_IMPOSTAZIONI))
    if imp is None:
        raise SystemExit("Manca impostazioni.json: prima va fatto --inizializza (vedi README.md).")
    imp["partenza_ns"] = ns(imp["partenza_utc"])
    if abs(float(imp.get("rischio_per_operazione", Mo.RISCHIO)) - Mo.RISCHIO) > 1e-12:
        raise SystemExit("impostazioni.json dice un rischio diverso da quello del motore della prova (1%): non si cambia qui.")
    return imp


# ================================================================================================ calcolo
@dataclasses.dataclass
class Esito:
    T: pd.DataFrame                      # operazioni con i costi (colonne di motore.con_costi), l'ultima può essere aperta
    R: Mo.Regole | None
    errore: str | None = None
    secondi: float = 0.0
    frontiera: bool = False              # l'ultima uscita (a tempo) è stata decisa grazie alla frontiera


def filtra_intenzioni(I: Mo.Intenzioni, t0: int) -> Mo.Intenzioni:
    """Solo le entrate decise (o valide) dalla partenza in poi: la gara parte senza posizioni."""
    sel = np.flatnonzero(np.asarray(I.t_att, np.int64) >= t0)
    kw = {}
    for f in dataclasses.fields(I):
        v = getattr(I, f.name)
        kw[f.name] = v[sel] if isinstance(v, np.ndarray) else ([v[i] for i in sel] if isinstance(v, list) else v)
    return Mo.Intenzioni(**kw)


def base_da(df: pd.DataFrame) -> D.Base:
    d = df[PREZZI].astype(float)
    d.index = pd.DatetimeIndex(df.index).as_unit("ns")
    return D.Base(d, 1, "PAXG dal vivo")


def _uguali(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if len(a) != len(b):
        return False
    if len(a) == 0:
        return True
    for c in ("t_in", "lato", "t_out", "uscita", "perche"):
        if not (a[c].to_numpy() == b[c].to_numpy()).all():
            return False
    for c in ("px_in", "px_out"):
        if not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=1e-9):
            return False
    return True


def calcola(df: pd.DataFrame, combinazioni: list[dict], t0: int, frontiera: int | None) -> tuple[D.Base, dict, S.Mercato]:
    """Rifà tutte le combinazioni dalla partenza t0 sullo storico df (minuti con scambi, orari dell'XAUUSD), come
    prova.py: stessa funzione della strategia sulla base dei minuti, motore.esegui, motore.con_costi (esposizione 1×
    per le strategie che la prova esegue così, cioè la notte asiatica).
    frontiera = primo istante non ancora coperto dai dati (fine dell'ultimo minuto visto da Kraken): le uscite a
    tempo con l'ora fissata entro la frontiera sono già decise anche se la candela dopo non è ancora arrivata (pausa
    delle 17-18 di New York, fine settimana)."""
    df = tieni_orari(df)
    B = base_da(df)
    M = S.Mercato(B)
    Bx = None
    if frontiera is not None and B.n and frontiera > int(B.t[-1]):
        c = float(B.c[-1])
        riga = pd.DataFrame({"open": [c], "high": [c], "low": [c], "close": [c], "volume": [0.0]},
                            index=indice_ns([int(frontiera)]))
        Bx = base_da(pd.concat([df[PREZZI], riga]))
    esiti = {}
    for comb in combinazioni:
        t_a = time.time()
        try:
            s = S.PER_ID[comb["strategia"]]
            vb = "V1" if comb["variante"] == "V1+BP" else comb["variante"]
            I, R = s["f"](M, int(comb["tf_min"]), vb)
            R.bp = comb["variante"] == "V1+BP"
            I = filtra_intenzioni(I, t0)
            T = Mo.esegui(B, I, R)
            da_frontiera = False
            if len(T) and T["uscita"].iloc[-1] == "fine dati" and Bx is not None:
                # la base estesa con una candela segnaposto alla frontiera serve solo a sapere se l'uscita a tempo è
                # già decisa: si accetta solo un'uscita «tempo» su una candela vera (prezzi veri, mai il segnaposto)
                Tx = Mo.esegui(Bx, I, R)
                k = len(T) - 1
                if (len(Tx) > k and _uguali(T.iloc[:k], Tx.iloc[:k]) and int(Tx["t_in"].iloc[k]) == int(T["t_in"].iloc[k])
                        and Tx["uscita"].iloc[k] == "tempo" and int(Tx["i_out"].iloc[k]) <= B.n - 1):
                    T = pd.concat([T.iloc[:k], Tx.iloc[[k]]], ignore_index=True)
                    da_frontiera = True
            T = Mo.con_costi(T, bool(s.get("esposizione"))) if len(T) else T
            esiti[comb["id"]] = Esito(T=T, R=R, secondi=time.time() - t_a, frontiera=da_frontiera)
        except Exception as e:                                   # una combinazione rotta non ferma le altre
            esiti[comb["id"]] = Esito(T=pd.DataFrame(), R=None, errore=f"{type(e).__name__}: {e}", secondi=time.time() - t_a)
    return B, esiti, M


def _fine_della_candela(M: S.Mercato, tf: int, n: int, frontiera: int) -> tuple[int | None, bool]:
    """Quando si chiude la n-esima candela da tf minuti contata dall'inizio dello storico: (tempo in ns, già chiusa).
    Se non è ancora chiusa la stima segue gli orari dell'XAUUSD (una candela per ogni fascia di orario aperto; con
    Kraken basta un minuto con scambi per fare la candela)."""
    C = M.candele(tf)
    if n <= C.n and int(C.fine[n - 1]) <= frontiera:
        return int(C.fine[n - 1]), True
    n_chiuse = int((C.fine <= frontiera).sum())
    mancano = n - n_chiuse
    giorni = int(mancano * tf / (23 * 60) * 7 / 5) + 5
    if giorni > 800:
        return None, False
    g = np.arange(frontiera - frontiera % MIN, frontiera - frontiera % MIN + giorni * D.GIORNO, MIN, dtype=np.int64)
    g = g[orari_xauusd(g)]
    if len(g) == 0:
        return None, False
    piatto = np.zeros(len(g))
    Cf = D.Candele(D.Base(pd.DataFrame({"open": piatto, "high": piatto, "low": piatto, "close": piatto, "volume": piatto},
                                       index=indice_ns(g)), 1, "orari futuri"), tf)
    future = [int(x) for x in Cf.fine]
    if C.n > n_chiuse and (Cf.n == 0 or int(Cf.start[0]) != int(C.start[n_chiuse])):
        future = [int(C.fine[n_chiuse])] + future           # la candela in corso finisce senza altri minuti
    return (future[mancano - 1], False) if mancano <= len(future) else (None, False)


def storico_della_combinazione(comb: dict, M: S.Mercato, frontiera: int) -> dict:
    """Se gli indicatori della combinazione hanno già abbastanza storico per decidere, e da quando."""
    sid, tf = comb["strategia"], int(comb["tf_min"])
    B = M.B
    inizio = int(B.t[0]) if B.n else frontiera
    if sid == "struttura":
        C = M.candele(tf)
        k = 3 if comb["variante"] == "V3" else 2
        _, v_h, c_h, _, v_l, c_l = S._swing(C.h, C.l, k)
        sh_u, sh_p = S._ultimi(c_h, v_h, C.n)
        sl_u, sl_p = S._ultimi(c_l, v_l, C.n)
        ok = np.flatnonzero(np.isfinite(sh_u) & np.isfinite(sh_p) & np.isfinite(sl_u) & np.isfinite(sl_p))
        cosa = f"due massimi e due minimi di swing confermati sulle candele da {NOME_TF.get(tf, tf)}"
        if len(ok) and int(C.fine[ok[0]]) <= frontiera:
            t, gia = int(C.fine[ok[0]]), True
        else:
            t, gia = None, False
        n_serve, tf_req = None, tf
    elif sid in STORICO_CHE_SERVE:
        cosa, n_serve, tf_req = STORICO_CHE_SERVE[sid]
        tf_req = S.TTFM_ABBINAMENTI[tf][0] if tf_req == "bias" else (tf_req or tf)
        t, gia = _fine_della_candela(M, tf_req, n_serve, frontiera)
    else:
        return {"pronta": True, "pronta_dal_utc": utc_txt(inizio), "pronta_dal_roma": roma_txt(inizio),
                "che_cosa_serve": "nessun indicatore lungo", "candele_che_servono": 0}
    C = M.candele(tf_req)
    out = {"pronta": bool(gia), "pronta_dal_utc": utc_txt(t) if t else None, "pronta_dal_roma": roma_txt(t) if t else None,
           "che_cosa_serve": cosa, "timeframe_delle_candele": NOME_TF.get(tf_req, "1g" if tf_req == 1440 else f"{tf_req}m"),
           "candele_che_servono": n_serve, "candele_chiuse_nello_storico": int((C.fine <= frontiera).sum())}
    if not gia:
        out["nota"] = ("non può ancora operare: l'indicatore non ha abbastanza candele"
                       + (f"; stima con gli orari dell'XAUUSD: dal {roma_txt(t)} di Roma" if t else ""))
    return out


COLONNE_OPERAZIONI = [
    "id", "gruppo", "strategia", "timeframe", "variante", "entrata_utc", "entrata_roma", "uscita_utc", "uscita_roma", "lato",
    "prezzo_entrata", "stop", "obiettivo", "prezzo_uscita", "uscita", "rischio_usd_oz", "usd_oz_prima_costi",
    "usd_oz_dopo_costi", "usd_oz_costi_doppi", "pct_prima_costi", "pct_dopo_costi", "spread_usd_oz", "swap_usd_oz",
    "notti_swap", "R_prima_costi", "R_dopo_costi", "leva", "conto_pct_prima_costi", "conto_pct_dopo_costi",
    "lotti_mt_conto_10000", "mt_profitto_prima_costi", "mt_spread", "mt_swap", "mt_profitto_dopo_costi", "perche"]
COLONNE_CAPITALE = ["capitale_prima_eur", "risultato_eur", "capitale_dopo_eur"]
CHIAVE = ["id", "entrata_utc"]


def tabella_operazioni(T: pd.DataFrame, comb: dict) -> pd.DataFrame:
    """Operazioni chiuse come testo (stesse colonne dei CSV di operazioni/ della ricerca, dove hanno senso)."""
    if T is None or T.empty:
        return pd.DataFrame(columns=COLONNE_OPERAZIONI)
    t_in, t_out = T["t_in"].to_numpy(np.int64), T["t_out"].to_numpy(np.int64)
    O = pd.DataFrame({
        "id": comb["id"], "gruppo": gruppo_della(comb), "strategia": comb["strategia"], "timeframe": comb["timeframe"],
        "variante": comb["variante"],
        "entrata_utc": indice_ns(t_in).strftime(FMT), "entrata_roma": D.roma(t_in).strftime(FMT),
        "uscita_utc": indice_ns(t_out).strftime(FMT), "uscita_roma": D.roma(t_out).strftime(FMT),
        "lato": np.where(T["lato"].to_numpy() > 0, "long", "short")})
    for col, src, n in (("prezzo_entrata", "px_in", 3), ("stop", "stop", 3), ("obiettivo", "obiettivo", 3),
                        ("prezzo_uscita", "px_out", 3)):
        O[col] = [_num(x, n) for x in T[src]]
    O["uscita"] = T["uscita"].astype(str).to_numpy()
    for col, src, n, k in (("rischio_usd_oz", "R_dist", 3, 1), ("usd_oz_prima_costi", "usd_oz_lordo", 3, 1),
                           ("usd_oz_dopo_costi", "usd_oz_netto", 3, 1), ("usd_oz_costi_doppi", "usd_oz_netto2", 3, 1),
                           ("pct_prima_costi", "pct_lordo", 4, 1), ("pct_dopo_costi", "pct_netto", 4, 1),
                           ("spread_usd_oz", "spread_usd_oz", 3, 1), ("swap_usd_oz", "swap_usd_oz", 3, 1),
                           ("notti_swap", "notti", 1, 1), ("R_prima_costi", "R_lordo", 3, 1), ("R_dopo_costi", "R_netto", 3, 1),
                           ("leva", "leva", 2, 1), ("conto_pct_prima_costi", "conto_lordo", 4, 100),
                           ("conto_pct_dopo_costi", "conto_netto", 4, 100), ("lotti_mt_conto_10000", "lotti", 2, 1),
                           ("mt_profitto_prima_costi", "mt_profitto_lordo", 2, 1), ("mt_spread", "mt_spread", 2, 1),
                           ("mt_swap", "mt_swap", 2, 1), ("mt_profitto_dopo_costi", "mt_profitto_netto", 2, 1)):
        O[col] = [_num(x * k, n) for x in T[src].to_numpy(float)]
    O["perche"] = T["perche"].astype(str).to_numpy()
    return O[COLONNE_OPERAZIONI]


def con_capitale(O: pd.DataFrame, capitale0: float) -> pd.DataFrame:
    """Capitale finto (parte da capitale0 €) operazione dopo operazione, per ogni combinazione."""
    O = O.sort_values(["entrata_utc", "id"], kind="stable").reset_index(drop=True)
    prima, ris, dopo = [""] * len(O), [""] * len(O), [""] * len(O)
    cap: dict = {}
    for i, (cid, p) in enumerate(zip(O["id"], O["conto_pct_dopo_costi"])):
        c0 = cap.get(cid, capitale0)
        c1 = c0 * (1 + float(p or 0) / 100)
        prima[i], ris[i], dopo[i] = _num(c0, 4), _num(c1 - c0, 4), _num(c1, 4)
        cap[cid] = c1
    O["capitale_prima_eur"], O["risultato_eur"], O["capitale_dopo_eur"] = prima, ris, dopo
    return O


def controlla_chiuse(vecchie: pd.DataFrame | None, nuove: pd.DataFrame, ids: set) -> tuple[dict, pd.DataFrame]:
    """Un'operazione già chiusa non deve cambiare mai: confronta il file di prima con il calcolo di adesso.
    Le righe vecchie restano come erano (anche se il calcolo nuovo le volesse diverse) e l'errore si segnala."""
    rapporto = {"ok": True, "operazioni_controllate": 0, "differenze": []}
    if vecchie is None or vecchie.empty:
        return rapporto, nuove
    v = vecchie[vecchie["id"].isin(ids)]
    rapporto["operazioni_controllate"] = int(len(v))
    rapporto["tolte_perche_combinazione_non_piu_in_gara"] = int(len(vecchie) - len(v))
    n_idx = {k: i for i, k in enumerate(zip(nuove["id"], nuove["entrata_utc"]))}
    for _, r in v.iterrows():
        k = (r["id"], r["entrata_utc"])
        if k not in n_idx:
            rapporto["differenze"].append({"id": k[0], "entrata_utc": k[1], "problema": "operazione sparita dal calcolo nuovo"})
            continue
        q = nuove.iloc[n_idx[k]]
        diverse = [c for c in COLONNE_OPERAZIONI if str(r[c]) != str(q[c])]
        if diverse:
            rapporto["differenze"].append({"id": k[0], "entrata_utc": k[1], "colonne": diverse,
                                           "prima": {c: str(r[c]) for c in diverse}, "adesso": {c: str(q[c]) for c in diverse}})
    rapporto["ok"] = not rapporto["differenze"]
    vecchie_chiavi = set(zip(v["id"], v["entrata_utc"]))
    aggiunte = nuove[[k not in vecchie_chiavi for k in zip(nuove["id"], nuove["entrata_utc"])]]
    unite = pd.concat([v[COLONNE_OPERAZIONI], aggiunte[COLONNE_OPERAZIONI]], ignore_index=True)
    rapporto["differenze"] = rapporto["differenze"][:30]
    return rapporto, unite


def leggi_operazioni(f: str, combinazioni: list[dict] | None = None) -> pd.DataFrame | None:
    """operazioni.csv come testo. Un file di prima dei gruppi non ha la colonna «gruppo»: si aggiunge dalle
    combinazioni (le righe vecchie erano tutte del gruppo «servono_minuti»), così il controllo delle chiuse confronta
    le stesse colonne."""
    if not os.path.exists(f):
        return None
    O = pd.read_csv(f, dtype=str, keep_default_na=False)
    if "gruppo" not in O.columns and "id" in O.columns:
        mappa = {c["id"]: gruppo_della(c) for c in (combinazioni or [])}
        O.insert(1, "gruppo", [mappa.get(i, "servono_minuti") for i in O["id"]])
    return O


# ================================================================================================ stato per il cruscotto
def prova_della_combinazione(comb: dict, ig: dict, ris: pd.DataFrame | None) -> dict:
    """Risultato della prova sugli anni mai visti (dal 2024) e se ha passato l'esame, da in_gara.json (o da
    risultati.csv se in_gara.json ha scelto un'altra variante)."""
    g = next((x for x in ig.get("strategie", []) if x["id"] == comb["strategia"] and int(x["tf_min"]) == int(comb["tf_min"])), None)
    mesi = ig.get("mesi_minuti") or []
    out = {"variante_scelta_adesso_in_in_gara_json": g["variante"] if g else None, "esame": None, "scelta": None, "passa": None}
    if g and g["variante"] == comb["variante"]:
        out["esame"], out["scelta"], out["passa"] = g.get("risultati_esame"), g.get("risultati_scelta"), g.get("passa")
    elif ris is not None and len(ris):
        q = ris[(ris["strategia"] == comb["strategia"]) & (ris["tf_min"] == int(comb["tf_min"])) & (ris["variante"] == comb["variante"])]
        for p in ("scelta", "esame"):
            r = q[q["periodo"] == p]
            if len(r):
                r = r.iloc[0]
                out[p] = {k: (None if pd.isna(r.get(k)) else round(float(r.get(k)), 4)) for k in
                          ("operazioni", "annuo_lordo", "annuo_netto", "annuo_netto2", "R_medio_lordo", "R_medio_netto",
                           "calo_netto", "vinte_netto") if k in r}
                out[p]["dal"], out[p]["al"] = r["dal"], r["al"]
        out["passa"] = False if out["esame"] else None
    e, sc = out["esame"], out["scelta"]
    if e:
        testo = (f"anni mai visti ({e.get('dal')} → {e.get('al')}): {pct_txt(e.get('annuo_netto'))} l'anno dopo i costi su "
                 f"{int(e.get('operazioni') or 0)} operazioni; " + ("PASSA l'esame" if out["passa"] else "NON passa l'esame"))
    else:
        testo = ("esame sugli anni mai visti non ancora fatto" + (f" (minuti della prova fino al {mesi[-1]})" if mesi else ""))
        if sc:
            testo += (f"; anni per scegliere ({sc.get('dal')} → {sc.get('al')}): {pct_txt(sc.get('annuo_netto'))} l'anno "
                      f"dopo i costi su {int(sc.get('operazioni') or 0)} operazioni")
    if g and g["variante"] != comb["variante"]:
        testo += f"; ATTENZIONE: in_gara.json adesso sceglie la variante {g['variante']} (vedi --aggiorna-varianti)"
    out["testo"] = testo
    return out


def posizione_aperta(r: pd.Series, B: D.Base, R: Mo.Regole | None, capitale: float) -> dict:
    lato = int(r["lato"])
    stop0 = float(r["stop"])
    stop_adesso = stop0
    if R is not None and lato in (R.trail or {}):
        lv = Mo._livelli_per_candela(B, R.trail[lato])[-1]
        if np.isfinite(lv):
            stop_adesso = max(stop0, float(lv)) if lato > 0 else min(stop0, float(lv))
    perche = str(r["perche"]).split(". USCITA:")[0].replace("ENTRATA: ", "", 1)
    esposizione = bool(R is not None and R.esposizione)
    return {"lato": "long" if lato > 0 else "short", "entrata_utc": utc_txt(int(r["t_in"])), "entrata_roma": roma_txt(int(r["t_in"])),
            "esposizione_1x": esposizione,           # vero = niente stop, tutto il capitale finto esposto 1 a 1 (come nella prova)
            "prezzo_entrata": round(float(r["px_in"]), 3), "stop": round(stop0, 3),
            "stop_adesso": round(stop_adesso, 3) if stop_adesso != stop0 else round(stop0, 3),
            "stop_che_segue": bool(R is not None and lato in (R.trail or {})),
            "obiettivo": None if not np.isfinite(float(r["obiettivo"])) else round(float(r["obiettivo"]), 3),
            "prezzo_adesso": round(float(r["px_out"]), 3),
            "guadagno_usd_oz_prima_costi": round(float(r["usd_oz_lordo"]), 3),
            "guadagno_usd_oz_dopo_costi": round(float(r["usd_oz_netto"]), 3),
            "guadagno_conto_pct_dopo_costi": round(float(r["conto_netto"]) * 100, 4),
            "guadagno_eur_dopo_costi": round(capitale * float(r["conto_netto"]), 4),
            "rischio_usd_oz": round(float(r["R_dist"]), 3), "leva": round(float(r["leva"]), 2),
            "perche": perche}


def stato_combinazione(comb: dict, es: Esito, O: pd.DataFrame, B: D.Base, ig: dict, ris, capitale0: float,
                       storico: dict | None = None) -> dict:
    mie = O[O["id"] == comb["id"]]
    capitale = float(mie["capitale_dopo_eur"].iloc[-1]) if len(mie) else capitale0
    netti = mie["usd_oz_dopo_costi"].astype(float) if len(mie) else pd.Series(dtype=float)
    pos = None
    if es.errore is None and len(es.T) and es.T["uscita"].iloc[-1] == "fine dati":
        pos = posizione_aperta(es.T.iloc[-1], B, es.R, capitale)
    ultima = None
    if len(mie):
        u = mie.iloc[-1]
        ultima = {"entrata_roma": u["entrata_roma"], "uscita_roma": u["uscita_roma"], "lato": u["lato"],
                  "usd_oz_dopo_costi": float(u["usd_oz_dopo_costi"]), "conto_pct_dopo_costi": float(u["conto_pct_dopo_costi"]),
                  "perche": u["perche"]}
    if es.errore:
        perche = "errore nel calcolo: " + es.errore
    elif pos:
        perche = pos["perche"]                       # la frase della strategia dice già «compro» o «vendo»
    elif storico is not None and not storico.get("pronta"):
        perche = (f"in attesa: {storico.get('che_cosa_serve')}; nello storico ci sono "
                  f"{storico.get('candele_chiuse_nello_storico')} candele chiuse"
                  + (f", potrà operare dal {storico['pronta_dal_roma']} di Roma" if storico.get("pronta_dal_roma") else ""))
    else:
        perche = "fuori: nessuna posizione aperta, aspetta il prossimo segnale"
    g = gruppo_della(comb)
    return {"id": comb["id"], "gruppo": g, "gruppo_nome": GRUPPI[g]["nome"], "strategia": comb["strategia"],
            "nome": comb["nome"], "timeframe": comb["timeframe"],
            "tf_min": comb["tf_min"], "variante": comb["variante"], "descrizione_variante": S.descrizione(comb["strategia"], comb["variante"]),
            "regole": comb.get("regole", ""), "esposizione_1x": bool(S.PER_ID[comb["strategia"]].get("esposizione")),
            "storico": storico, "capitale_eur": round(capitale, 4),
            "risultato_pct": round((capitale / capitale0 - 1) * 100, 4), "operazioni": int(len(mie)),
            "vinte": int((netti > 0).sum()), "perse": int((netti <= 0).sum()),
            "posizione_adesso": "fuori" if pos is None else ("compra" if pos["lato"] == "long" else "vendi"),
            "posizione": pos, "perche_adesso": perche, "ultima_operazione": ultima,
            "prova": prova_della_combinazione(comb, ig, ris), "errore": es.errore,
            "secondi_di_calcolo": round(es.secondi, 3)}


def avvisi_varianti(combinazioni: list[dict], ig: dict) -> list[str]:
    try:
        attese = {(c["strategia"], c["tf_min"]): c for c in combinazioni_da_in_gara(ig)}
    except Exception as e:
        return [f"in_gara.json non leggibile: {e}"]
    mie = {(c["strategia"], int(c["tf_min"])): c for c in combinazioni}
    out = []
    for k, c in attese.items():
        if k not in mie:
            out.append(f"in_gara.json ha una combinazione nuova non in gara: {c['id']} (vedi --aggiorna-varianti)")
        elif mie[k]["variante"] != c["variante"]:
            out.append(f"{mie[k]['id']}: in_gara.json adesso sceglie la variante {c['variante']} (vedi --aggiorna-varianti)")
        elif gruppo_della(mie[k]) != c["gruppo"]:
            out.append(f"{mie[k]['id']}: in_gara.json adesso la mette nel gruppo {c['gruppo']} (vedi --aggiorna-varianti)")
    for k, c in mie.items():
        if k not in attese:
            out.append(f"{c['id']}: non è più fra le combinazioni della gara al minuto in in_gara.json")
    return out


# ================================================================================================ un giro
def giro(cartella: str = QUI, scarica: bool = True, df: pd.DataFrame | None = None, imp: dict | None = None,
         frontiera: int | None = None, adesso: int | None = None, scrivi_file_dati: bool = True, muto: bool = False) -> dict:
    """Un giro completo: (una richiesta a Kraken) → conti rifatti dalla partenza → controllo delle chiuse → file."""
    t_inizio = time.time()
    say = (lambda *a: None) if muto else log
    imp = imp or leggi_impostazioni(cartella)
    imp.setdefault("partenza_ns", ns(imp["partenza_utc"]))
    f_dati, f_oper, f_stato = (os.path.join(cartella, x) for x in (FILE_DATI, FILE_OPERAZIONI, FILE_STATO))
    prec = leggi_json(f_stato) or {}
    adesso = int(adesso if adesso is not None else time.time() * 1e9)
    df = leggi_dati(f_dati) if df is None else df
    buchi = list(prec.get("buchi") or [])
    avvisi = []
    visto = ns(prec["ultimo_minuto_visto_utc"]) if prec.get("ultimo_minuto_visto_utc") else (int(df.index[-1].value) if len(df) else None)
    kr_info = dict(prec.get("kraken") or {})
    if scarica:
        kr_info = {"richiesta_utc": utc_txt(adesso)}
        try:
            since = (visto // 1_000_000_000) if visto else int(adesso // 1_000_000_000) - 12 * 3600
            kr = scarica_kraken(since)
            nuove = tieni_orari(kr["df"])
            if len(df):
                nuove = nuove[nuove.index > df.index[-1]]
            if visto and kr["piu_vecchia"] and kr["piu_vecchia"] > visto + MIN:
                griglia = np.arange(visto + MIN, kr["piu_vecchia"], MIN, dtype=np.int64)
                di_borsa = int(orari_xauusd(griglia).sum())
                buchi.append({"dal_utc": utc_txt(visto + MIN), "al_utc": utc_txt(kr["piu_vecchia"] - MIN),
                              "minuti": int(len(griglia)), "minuti_di_borsa": di_borsa, "scoperto_utc": utc_txt(adesso),
                              "nota": "giri saltati per più di 12 ore: Kraken non ha più quelle candele, nessuna candela inventata"})
                avvisi.append(f"buco di {len(griglia)} minuti ({di_borsa} di borsa) prima di {utc_txt(kr['piu_vecchia'])}")
            if len(nuove):
                df = pd.concat([df, nuove])
                if scrivi_file_dati:
                    scrivi_dati(f_dati, df)
            if kr["ultima_chiusa"]:
                visto = max(visto or 0, kr["ultima_chiusa"])
            kr_info.update({"esito": "ok", "candele_ricevute": kr["chiuse"], "senza_scambi": kr["senza_scambi"],
                            "minuti_nuovi_salvati": int(len(nuove))})
            say(f"Kraken: {kr['chiuse']} candele chiuse, {kr['senza_scambi']} senza scambi, {len(nuove)} minuti nuovi salvati")
        except Exception as e:
            kr_info["esito"] = f"errore: {e}"
            avvisi.append(f"Kraken non ha risposto ({e}): conti rifatti sui dati già salvati")
            say("ATTENZIONE Kraken:", e)
    if frontiera is None:
        frontiera = (visto + MIN) if visto else None
    combinazioni = imp["combinazioni"]
    if df.empty:
        raise SystemExit("Nessun dato: prima va fatto --inizializza.")
    t_calc = time.time()
    B, esiti, M = calcola(df, combinazioni, imp["partenza_ns"], frontiera)
    secondi_calcolo = time.time() - t_calc
    fr = int(frontiera) if frontiera is not None else int(B.t[-1]) + MIN
    storici = {}
    for c in combinazioni:
        try:
            storici[c["id"]] = storico_della_combinazione(c, M, fr)
        except Exception as e:                                   # solo informazione: non ferma il giro
            storici[c["id"]] = {"pronta": None, "nota": f"non calcolato: {type(e).__name__}: {e}"}
    capitale0 = float(imp.get("capitale_iniziale_eur", 100.0))
    nuove_tab = [tabella_operazioni(es.T[es.T["uscita"] != "fine dati"] if len(es.T) else es.T, c)
                 for c, es in ((c, esiti[c["id"]]) for c in combinazioni)]
    nuove_tab = [x for x in nuove_tab if len(x)]
    nuove = pd.concat(nuove_tab, ignore_index=True) if nuove_tab else pd.DataFrame(columns=COLONNE_OPERAZIONI)
    vecchie = leggi_operazioni(f_oper, combinazioni)
    errate = {c["id"] for c in combinazioni if esiti[c["id"]].errore}
    if errate and vecchie is not None:                 # combinazione in errore: le sue chiuse restano com'erano
        nuove = pd.concat([nuove[~nuove["id"].isin(errate)], vecchie[vecchie["id"].isin(errate)][COLONNE_OPERAZIONI]],
                          ignore_index=True)
    rapporto, unite = controlla_chiuse(vecchie, nuove, {c["id"] for c in combinazioni})
    if not rapporto["ok"]:
        avvisi.append(f"CONTROLLO NON PASSATO: {len(rapporto['differenze'])} operazioni chiuse cambiate (le righe vecchie restano)")
        say("ERRORE: operazioni chiuse cambiate:", json.dumps(rapporto["differenze"][:3], ensure_ascii=False))
    O = con_capitale(unite, capitale0) if len(unite) else pd.DataFrame(columns=COLONNE_OPERAZIONI + COLONNE_CAPITALE)
    O = O[COLONNE_OPERAZIONI + COLONNE_CAPITALE]
    scrivi_testo(f_oper, O.to_csv(index=False, lineterminator="\n"))
    ig, ris = in_gara(), risultati_prova()
    avvisi += avvisi_varianti(combinazioni, ig)
    avvisi += [f"{c['id']}: {esiti[c['id']].errore}" for c in combinazioni if esiti[c["id"]].errore]
    righe = [stato_combinazione(c, esiti[c["id"]], O, B, ig, ris, capitale0, storici.get(c["id"])) for c in combinazioni]
    nuove_chiuse = int(len(O) - (len(vecchie) if vecchie is not None else 0))
    ultimo = int(B.t[-1])
    fonti = df["fonte"].value_counts().to_dict()
    per_gruppo = {}
    for g in ORDINE_GRUPPI:
        rg = [r for r in righe if r["gruppo"] == g]
        if not rg:
            continue
        per_gruppo[g] = {"nome": GRUPPI[g]["nome"], "combinazioni": len(rg),
                         "con_posizione_aperta": sum(r["posizione"] is not None for r in rg),
                         "operazioni_chiuse": int(sum(r["operazioni"] for r in rg)),
                         "in_attesa_di_storico": [r["id"] for r in rg if r["storico"] and r["storico"].get("pronta") is False],
                         "capitale_iniziale_eur": round(capitale0 * len(rg), 2),
                         "capitale_adesso_eur": round(sum(r["capitale_eur"] for r in rg), 4),
                         "in_guadagno": sum(r["capitale_eur"] > capitale0 for r in rg),
                         "in_perdita": sum(r["capitale_eur"] < capitale0 for r in rg)}
    stato = {
        "nota": "SOLDI FINTI. Simulazione della gara al minuto sull'oro: nessuna strategia garantisce un guadagno.",
        "aggiornato_utc": utc_txt(adesso), "aggiornato_roma": roma_txt(adesso),
        "ultima_candela_utc": utc_txt(ultimo), "ultima_candela_roma": roma_txt(ultimo),
        "ultima_candela_fonte": str(df["fonte"].iloc[-1]), "ultimo_prezzo": round(float(B.c[-1]), 3),
        "ultimo_minuto_visto_utc": utc_txt(visto) if visto else None,
        "partenza": {"giorno_di_borsa": imp.get("partenza_giorno_di_borsa"), "dal_utc": imp["partenza_utc"],
                     "dal_roma": roma_txt(imp["partenza_ns"])},
        "capitale_iniziale_eur": capitale0, "rischio_per_operazione": Mo.RISCHIO,
        "fonti": {"dal_vivo": "Kraken PAXG/USD, candele da 1 minuto (api.kraken.com, pubblico)",
                  "storico_iniziale": "Binance PAXG/USDT, candele da 1 minuto (solo per far partire gli indicatori)",
                  "minuti_salvati": {str(k): int(v) for k, v in fonti.items()},
                  "differenza_binance_kraken": (imp.get("storico_iniziale") or {}).get("differenza_binance_kraken")},
        "kraken": kr_info, "buchi": buchi,
        "controllo_operazioni_chiuse": rapporto,
        "avvisi": avvisi,
        "gruppi": gruppi_in_breve(combinazioni),
        "riepilogo": {"combinazioni": len(combinazioni), "con_posizione_aperta": sum(r["posizione"] is not None for r in righe),
                      "operazioni_chiuse": int(len(O)), "operazioni_nuove_in_questo_giro": nuove_chiuse,
                      "in_attesa_di_storico": [r["id"] for r in righe if r["storico"] and r["storico"].get("pronta") is False],
                      "per_gruppo": per_gruppo},
        "secondi_di_calcolo": round(secondi_calcolo, 2), "secondi_del_giro": round(time.time() - t_inizio, 2),
        "combinazioni": righe,
    }
    scrivi_json(f_stato, stato)
    say(f"Conti rifatti in {secondi_calcolo:.1f} s: {len(O)} operazioni chiuse ({nuove_chiuse} nuove), "
        f"{stato['riepilogo']['con_posizione_aperta']} posizioni aperte, controllo {'ok' if rapporto['ok'] else 'NON PASSATO'}")
    return {"ok": rapporto["ok"], "rapporto": rapporto, "operazioni": O, "stato": stato, "esiti": esiti,
            "secondi_calcolo": secondi_calcolo, "uscite_decise_alla_frontiera": sum(es.frontiera for es in esiti.values())}


# ================================================================================================ inizializzazione
def inizializza(cartella: str, giorni: int, forza: bool):
    f_dati, f_imp = os.path.join(cartella, FILE_DATI), os.path.join(cartella, FILE_IMPOSTAZIONI)
    if os.path.exists(f_dati) and not forza:
        raise SystemExit("PAXGUSD_1m.csv c'è già: per rifare lo storico da capo serve --forza (si perde la gara).")
    adesso = int(time.time() * 1e9)
    log("Kraken: una richiesta (ultime 720 candele da 1 minuto)")
    kr = scarica_kraken(0)
    vecchia = kr["piu_vecchia"]
    log(f"  {kr['chiuse']} candele chiuse dal {utc_txt(vecchia)} al {utc_txt(kr['ultima_chiusa'])} UTC, {kr['senza_scambi']} senza scambi")
    da = int(pd.Timestamp(vecchia).normalize().value) - giorni * D.GIORNO
    a_ms = (kr["ultima_chiusa"] + MIN) // 1_000_000
    log(f"Binance: storico dal {utc_txt(da)} (una richiesta da 1.000 minuti alla volta)")
    bn, info_bn = scarica_binance(da // 1_000_000, a_ms)
    log(f"  {info_bn['richieste']} richieste, {len(bn)} minuti con scambi, {info_bn['senza_scambi']} senza scambi, "
        f"peso massimo {info_bn['peso_max_al_minuto']} su 6.000 al minuto")
    diff = differenza_prezzi(bn, kr["df"])
    diff_orari = differenza_prezzi(tieni_orari(bn), tieni_orari(kr["df"]))
    log("  differenza Binance − Kraken:", json.dumps(diff, ensure_ascii=False))
    bn_prima = bn[bn.index < pd.Timestamp(vecchia)]
    storico = pd.concat([bn_prima, kr["df"]]).sort_index()
    storico = tieni_orari(storico[~storico.index.duplicated(keep="last")])
    scrivi_dati(f_dati, storico)
    giorno, inizio = primo_giorno_intero_da(vecchia)
    ig = in_gara()
    comb = combinazioni_da_in_gara(ig)
    imp = {
        "nota": "Gara al minuto dell'oro con SOLDI FINTI. La partenza non si cambia: ogni giro rifà i conti da qui.",
        "creato_utc": utc_txt(adesso),
        "partenza_giorno_di_borsa": str(giorno.date()),
        "partenza_utc": utc_txt(inizio), "partenza_roma": roma_txt(inizio),
        "partenza_spiegazione": ("primo giorno di borsa intero dopo lo storico iniziale di Binance: comincia alle 17:00 di "
                                 "New York del giorno prima ed è tutto coperto dalle candele di Kraken"),
        "capitale_iniziale_eur": 100.0, "rischio_per_operazione": Mo.RISCHIO, "leva_massima": Mo.LEVA_MAX,
        "costi_dal_motore_della_prova": {"spread_usd_oz": Mo.SPREAD, "swap_long_anno": Mo.SWAP_LONG,
                                         "swap_short_anno": Mo.SWAP_SHORT,
                                         "nota": "da torneo/oro_minuti/motore.py (REGOLE_FISSATE.md, regola 10): qui solo per memoria"},
        "fonte_dal_vivo": "Kraken PAXG/USD 1 minuto", "fonte_storico_iniziale": "Binance PAXG/USDT 1 minuto",
        "storico_iniziale": {"dal_utc": utc_txt(int(bn.index[0].value)), "al_utc": utc_txt(int(bn_prima.index[-1].value)),
                             "giorni_di_calendario": giorni, "richieste_binance": info_bn["richieste"],
                             "minuti_binance_salvati": int((storico["fonte"] == "binance").sum()),
                             "minuti_kraken_salvati": int((storico["fonte"] == "kraken").sum()),
                             "kraken_dal_utc": utc_txt(vecchia),
                             "differenza_binance_kraken": diff, "differenza_binance_kraken_solo_orari_xauusd": diff_orari},
        "combinazioni_da": COMBINAZIONI_DA,
        "in_gara_json_creato": ig.get("creato"),
        "gruppi": gruppi_in_breve(comb),
        "combinazioni": comb,
    }
    scrivi_json(f_imp, imp)
    scrivi_json(os.path.join(cartella, FILE_STATO), {"ultimo_minuto_visto_utc": utc_txt(kr["ultima_chiusa"]),
                                                      "kraken": {"esito": "ok", "richiesta_utc": utc_txt(adesso)}, "buchi": []})
    f_oper = os.path.join(cartella, FILE_OPERAZIONI)
    if os.path.exists(f_oper) and forza:
        os.remove(f_oper)
    log(f"Storico salvato: {len(storico)} minuti; partenza della gara {giorno.date()} (dalle {roma_txt(inizio)} di Roma); "
        f"{len(comb)} combinazioni")


def aggiorna_varianti(cartella: str):
    """Prende da in_gara.json le varianti scelte e le combinazioni dei due gruppi. Partenza, capitale e storico non
    cambiano; una combinazione nuova (o con variante nuova) parte da 100 € dalla stessa partenza."""
    f_imp = os.path.join(cartella, FILE_IMPOSTAZIONI)
    imp = leggi_json(f_imp)
    ig = in_gara()
    nuove = combinazioni_da_in_gara(ig)
    vecchie = {c["id"] for c in imp["combinazioni"]}
    for c in nuove:
        if c["id"] not in vecchie:
            log(f"entra ({c['gruppo']}):", c["id"])
    for i in sorted(vecchie - {c["id"] for c in nuove}):
        log("esce (le sue operazioni spariscono da operazioni.csv al prossimo giro):", i)
    imp["combinazioni"] = nuove
    imp["combinazioni_da"] = COMBINAZIONI_DA
    imp["gruppi"] = gruppi_in_breve(nuove)
    imp["in_gara_json_creato"] = ig.get("creato")
    imp["varianti_aggiornate_utc"] = utc_txt(int(time.time() * 1e9))
    scrivi_json(f_imp, imp)
    log(f"{len(nuove)} combinazioni (" + ", ".join(f"{g['nome']}: {g['combinazioni']}" for g in imp["gruppi"])
        + f"); le nuove ripartono dalla stessa partenza ({imp['partenza_utc']} UTC)")


# ================================================================================================ prove
def _imp_prova(imp: dict, partenza: int) -> dict:
    q = dict(imp)
    q["partenza_utc"], q["partenza_ns"] = utc_txt(partenza), int(partenza)
    q["partenza_giorno_di_borsa"] = "prova"
    return q


def _chiuse_calcolo_unico(df: pd.DataFrame, combinazioni: list[dict], t0: int) -> pd.DataFrame:
    """Un solo calcolo come in prova.py (stessa funzione della strategia, motore.esegui, motore.con_costi) su tutti i
    dati, con la sola differenza della partenza: entrate dalla partenza in poi."""
    B = D.Base(tieni_orari(df)[PREZZI].astype(float), 1, "minuti")
    M = S.Mercato(B)
    parti = []
    for c in combinazioni:
        s = S.PER_ID[c["strategia"]]
        vb = "V1" if c["variante"] == "V1+BP" else c["variante"]
        I, R = s["f"](M, int(c["tf_min"]), vb)
        R.bp = c["variante"] == "V1+BP"
        T = Mo.esegui(B, filtra_intenzioni(I, t0), R)
        if len(T):
            T = Mo.con_costi(T, bool(s.get("esposizione")))
            parti.append(tabella_operazioni(T, c).assign(_aperta=(T["uscita"] == "fine dati").to_numpy()))
    return pd.concat(parti, ignore_index=True) if parti else pd.DataFrame(columns=COLONNE_OPERAZIONI + ["_aperta"])


def prova_dal_vivo(df: pd.DataFrame, imp: dict, giorni: int = 14, blocco_min: int = 30, etichetta: str = "",
                   combinazioni: list[dict] | None = None) -> dict:
    """Prova 1: i dati arrivano a blocchi di 30 minuti come dal vivo; a ogni blocco un giro vero del programma (con il
    controllo delle chiuse). Alla fine le operazioni chiuse devono essere identiche a quelle di un solo calcolo."""
    df = tieni_orari(df)
    fine = int(df.index[-1].value) + MIN
    _, partenza = primo_giorno_intero_da(fine - giorni * D.GIORNO)
    q = _imp_prova(imp, partenza)
    if combinazioni is not None:
        q["combinazioni"] = combinazioni
    blocchi = np.arange(partenza + blocco_min * MIN, fine + blocco_min * MIN, blocco_min * MIN, dtype=np.int64)
    t_idx = df.index.asi8
    n_giri, n_saltati, problemi, tempi, n_frontiera = 0, 0, [], [], 0
    prima_vuota = True
    with tempfile.TemporaryDirectory() as tmp:
        k_prec = -1
        for b in blocchi:
            k = int(np.searchsorted(t_idx, b, "left"))
            nuove = k > k_prec
            if not nuove and not prima_vuota:
                n_saltati += 1                       # mercato chiuso e niente di nuovo da decidere
                continue
            prima_vuota = nuove
            r = giro(tmp, scarica=False, df=df.iloc[:k], imp=q, frontiera=int(b), adesso=int(b), muto=True)
            tempi.append(r["secondi_calcolo"])
            n_frontiera += r["uscite_decise_alla_frontiera"]
            n_giri += 1
            if not r["ok"]:
                problemi.append({"blocco_utc": utc_txt(b), "differenze": r["rapporto"]["differenze"][:5]})
            k_prec = k
        dal_vivo = leggi_operazioni(os.path.join(tmp, FILE_OPERAZIONI), q["combinazioni"])
    unico = _chiuse_calcolo_unico(df, q["combinazioni"], partenza)
    chiuse_unico = unico[~unico["_aperta"]]
    aperte_unico = unico[unico["_aperta"]]
    dv = dal_vivo if dal_vivo is not None else pd.DataFrame(columns=COLONNE_OPERAZIONI)
    chiave_dv = {k: i for i, k in enumerate(zip(dv["id"], dv["entrata_utc"]))}
    diverse, mancanti = [], []
    for _, r in chiuse_unico.iterrows():
        k = (r["id"], r["entrata_utc"])
        if k not in chiave_dv:
            mancanti.append(k)
            continue
        q_ = dv.iloc[chiave_dv[k]]
        cc = [c for c in COLONNE_OPERAZIONI if str(r[c]) != str(q_[c])]
        if cc:
            diverse.append({"id": k[0], "entrata_utc": k[1], "colonne": cc,
                            "unico": {c: str(r[c]) for c in cc}, "dal_vivo": {c: str(q_[c]) for c in cc}})
    chiavi_unico = set(zip(chiuse_unico["id"], chiuse_unico["entrata_utc"]))
    in_piu = [k for k in chiave_dv if k not in chiavi_unico]
    # le «in più» ammesse: uscita a tempo già decisa dalla frontiera, aperte nel calcolo unico con la stessa entrata
    aperte_k = set(zip(aperte_unico["id"], aperte_unico["entrata_utc"]))
    in_piu_spiegate = [k for k in in_piu if k in aperte_k]
    return {"etichetta": etichetta, "partenza_utc": utc_txt(partenza), "fine_utc": utc_txt(fine),
            "giorni": giorni, "blocchi_minuti": blocco_min, "giri_fatti": n_giri, "blocchi_saltati_mercato_chiuso": n_saltati,
            "minuti": int(len(df)), "uscite_a_tempo_decise_alla_frontiera_nei_giri": int(n_frontiera),
            "secondi_medi_per_giro": round(float(np.mean(tempi)), 2) if tempi else None,
            "controlli_non_passati": len(problemi), "problemi": problemi[:5],
            "operazioni_chiuse_calcolo_unico": int(len(chiuse_unico)), "operazioni_chiuse_dal_vivo": int(len(dv)),
            "identiche": int(len(chiuse_unico) - len(diverse) - len(mancanti)), "diverse": diverse[:10],
            "mancanti_dal_vivo": [list(x) for x in mancanti[:10]], "in_piu_dal_vivo": [list(x) for x in in_piu if x not in in_piu_spiegate][:10],
            "in_piu_dal_vivo_uscita_a_tempo_gia_decisa": len(in_piu_spiegate),
            "combinazioni": len(q["combinazioni"]),
            "per_gruppo": {g: int(chiuse_unico["gruppo"].eq(g).sum()) for g in ORDINE_GRUPPI},
            "combinazioni_senza_operazioni": sorted(set(c["id"] for c in q["combinazioni"]) - set(chiuse_unico["id"])),
            "per_combinazione": chiuse_unico["id"].value_counts().to_dict(),
            "passata": not problemi and not diverse and not mancanti and len(in_piu) == len(in_piu_spiegate)}


def prova_futuro(df: pd.DataFrame, imp: dict, tagli: int = 40, giorni: int = 14, seme: int = 7,
                 combinazioni: list[dict] | None = None) -> dict:
    """Prova 2: tagliando i dati a un'ora T (scelta a caso, non allineata alle candele) le operazioni chiuse prima di
    T non cambiano, le entrate prima di T sono le stesse, e nessuna operazione chiusa col taglio sparisce dopo."""
    df = tieni_orari(df)
    fine = int(df.index[-1].value) + MIN
    _, partenza = primo_giorno_intero_da(fine - giorni * D.GIORNO)
    q = _imp_prova(imp, partenza)
    if combinazioni is not None:
        q["combinazioni"] = combinazioni
    t_idx = df.index.asi8
    _, es_tutti, _ = calcola(df, q["combinazioni"], partenza, fine)
    tutte = {c["id"]: es_tutti[c["id"]].T for c in q["combinazioni"]}
    rnd = random.Random(seme)
    candidati = t_idx[(t_idx > partenza + 60 * MIN) & (t_idx < fine - 30 * MIN)]
    scelti = sorted(rnd.sample(list(candidati), min(tagli, len(candidati))))
    n_chiuse_cfr, n_entrate_cfr, errori, tempi = 0, 0, [], []
    chiuse_per_gruppo = {g: 0 for g in ORDINE_GRUPPI}
    for T_cut in scelti:
        T_cut = int(T_cut) + rnd.choice([0, 1, 2, 3]) * MIN          # anche minuti senza scambi
        k = int(np.searchsorted(t_idx, T_cut, "left"))
        t_a = time.time()
        _, es, _ = calcola(df.iloc[:k], q["combinazioni"], partenza, T_cut)
        tempi.append(time.time() - t_a)
        for c in q["combinazioni"]:
            A, Bt = es[c["id"]].T, tutte[c["id"]]
            if es[c["id"]].errore or es_tutti[c["id"]].errore:
                errori.append({"taglio_utc": utc_txt(T_cut), "id": c["id"], "errore": es[c["id"]].errore or es_tutti[c["id"]].errore})
                continue
            if A is None or len(A) == 0:
                Ae = pd.DataFrame(columns=["t_in"])
            else:
                Ae = A
            # entrate prima di T: stesse nei due calcoli
            ea = Ae[Ae["t_in"] < T_cut] if len(Ae) else Ae
            eb = Bt[Bt["t_in"] < T_cut] if len(Bt) else Bt
            n_entrate_cfr += len(eb)
            if len(ea) != len(eb) or (len(ea) and not (
                    (ea["t_in"].to_numpy() == eb["t_in"].to_numpy()).all() and (ea["lato"].to_numpy() == eb["lato"].to_numpy()).all()
                    and np.allclose(ea["px_in"].to_numpy(float), eb["px_in"].to_numpy(float))
                    and np.allclose(ea["stop"].to_numpy(float), eb["stop"].to_numpy(float), equal_nan=True))):
                errori.append({"taglio_utc": utc_txt(T_cut), "id": c["id"], "problema": "entrate prima del taglio diverse",
                               "col_taglio": len(ea), "tutti_i_dati": len(eb)})
                continue
            # chiuse col taglio: identiche (tutte le colonne) a quelle con tutti i dati
            if len(Ae):
                ca = tabella_operazioni(Ae[Ae["uscita"] != "fine dati"], c)
                cb = tabella_operazioni(Bt, c)
                ib = {kk: i for i, kk in enumerate(cb["entrata_utc"])}
                for _, r in ca.iterrows():
                    n_chiuse_cfr += 1
                    chiuse_per_gruppo[gruppo_della(c)] += 1
                    j = ib.get(r["entrata_utc"])
                    if j is None:
                        errori.append({"taglio_utc": utc_txt(T_cut), "id": c["id"], "entrata_utc": r["entrata_utc"],
                                       "problema": "chiusa col taglio ma sparita con tutti i dati"})
                        continue
                    cc = [x for x in COLONNE_OPERAZIONI if str(r[x]) != str(cb.iloc[j][x])]
                    if cc:
                        errori.append({"taglio_utc": utc_txt(T_cut), "id": c["id"], "entrata_utc": r["entrata_utc"],
                                       "colonne": cc, "col_taglio": {x: str(r[x]) for x in cc},
                                       "tutti_i_dati": {x: str(cb.iloc[j][x]) for x in cc}})
    return {"partenza_utc": utc_txt(partenza), "fine_utc": utc_txt(fine), "tagli": len(scelti),
            "operazioni_chiuse_confrontate": n_chiuse_cfr, "entrate_confrontate": n_entrate_cfr,
            "combinazioni": len(q["combinazioni"]), "chiuse_confrontate_per_gruppo": chiuse_per_gruppo,
            "errori": errori[:10], "numero_errori": len(errori),
            "secondi_medi_per_calcolo": round(float(np.mean(tempi)), 2) if tempi else None,
            "passata": not errori}


def prova_controllo(df: pd.DataFrame, imp: dict, giorni: int = 14) -> dict:
    """Prova 7: il controllo delle operazioni chiuse se ne accorge davvero. Su una cartella di prova:
    (a) un operazioni.csv di prima dei gruppi (senza la colonna «gruppo») passa il controllo;
    (b) una riga chiusa cambiata a mano (prezzo d'uscita + 1 $) viene trovata: il giro dice ok = falso e resta la riga
        com'era nel file;
    (c) una riga di una combinazione della gara che il calcolo non rifà viene segnalata come sparita e resta;
    (d) le righe di una combinazione non più in gara si tolgono e si contano, senza errore."""
    df = tieni_orari(df)
    fine = int(df.index[-1].value) + MIN
    _, partenza = primo_giorno_intero_da(fine - giorni * D.GIORNO)
    q = _imp_prova(imp, partenza)
    out = {"partenza_utc": utc_txt(partenza), "fine_utc": utc_txt(fine)}

    def un_giro(tmp):
        return giro(tmp, scarica=False, df=df, imp=q, frontiera=fine, adesso=fine, muto=True)

    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, FILE_OPERAZIONI)
        un_giro(tmp)
        pulito = open(f, encoding="utf-8").read()
        O = pd.read_csv(io.StringIO(pulito), dtype=str, keep_default_na=False)
        out["operazioni_chiuse"] = int(len(O))
        if len(O) == 0:
            out["passata"] = False
            out["nota"] = "nessuna operazione chiusa: prova non possibile"
            return out
        # (a) file senza la colonna «gruppo»
        scrivi_testo(f, O.drop(columns=["gruppo"]).to_csv(index=False, lineterminator="\n"))
        ra = un_giro(tmp)
        out["a_file_senza_gruppo"] = {"ok": ra["ok"], "controllate": ra["rapporto"]["operazioni_controllate"],
                                      "colonna_gruppo_rimessa": "gruppo" in pd.read_csv(f, nrows=0).columns}
        # (b) una riga cambiata a mano
        i = len(O) // 2
        cambiata = O.copy()
        vero = cambiata.loc[i, "prezzo_uscita"]
        cambiata.loc[i, "prezzo_uscita"] = repr(round(float(vero) + 1.0, 3))
        scrivi_testo(f, cambiata.to_csv(index=False, lineterminator="\n"))
        rb = un_giro(tmp)
        dopo = pd.read_csv(f, dtype=str, keep_default_na=False)
        riga = dopo[(dopo["id"] == O.loc[i, "id"]) & (dopo["entrata_utc"] == O.loc[i, "entrata_utc"])]
        diff = rb["rapporto"]["differenze"]
        out["b_riga_cambiata"] = {"id": O.loc[i, "id"], "entrata_utc": O.loc[i, "entrata_utc"],
                                  "prezzo_uscita_vero": vero, "messo_a_mano": cambiata.loc[i, "prezzo_uscita"],
                                  "ok_del_giro": rb["ok"], "differenze_trovate": len(diff),
                                  "colonne_segnalate": diff[0].get("colonne") if diff else None,
                                  "resta_la_riga_del_file": bool(len(riga) == 1 and riga["prezzo_uscita"].iloc[0] == cambiata.loc[i, "prezzo_uscita"])}
        # (c) una riga che il calcolo non rifà
        finta = O.iloc[[0]].copy()
        finta["entrata_utc"] = utc_txt(partenza - 7 * D.GIORNO)
        scrivi_testo(f, pd.concat([O, finta], ignore_index=True).to_csv(index=False, lineterminator="\n"))
        rc = un_giro(tmp)
        dopo = pd.read_csv(f, dtype=str, keep_default_na=False)
        out["c_riga_sparita"] = {"ok_del_giro": rc["ok"],
                                 "problemi": [d.get("problema") for d in rc["rapporto"]["differenze"]],
                                 "resta_nel_file": bool(((dopo["id"] == finta["id"].iloc[0]) & (dopo["entrata_utc"] == finta["entrata_utc"].iloc[0])).any())}
        # (d) una combinazione non più in gara
        uscita = O.iloc[[0]].copy()
        uscita["id"] = "combinazione_tolta_1m_V9"
        scrivi_testo(f, pd.concat([O, uscita], ignore_index=True).to_csv(index=False, lineterminator="\n"))
        rd = un_giro(tmp)
        dopo = pd.read_csv(f, dtype=str, keep_default_na=False)
        out["d_combinazione_tolta"] = {"ok_del_giro": rd["ok"],
                                       "tolte": rd["rapporto"].get("tolte_perche_combinazione_non_piu_in_gara"),
                                       "ancora_nel_file": bool((dopo["id"] == "combinazione_tolta_1m_V9").any())}
    out["passata"] = bool(out["a_file_senza_gruppo"]["ok"] and out["a_file_senza_gruppo"]["colonna_gruppo_rimessa"]
                          and not out["b_riga_cambiata"]["ok_del_giro"] and out["b_riga_cambiata"]["resta_la_riga_del_file"]
                          and out["b_riga_cambiata"]["colonne_segnalate"] == ["prezzo_uscita"]
                          and not out["c_riga_sparita"]["ok_del_giro"] and out["c_riga_sparita"]["resta_nel_file"]
                          and out["d_combinazione_tolta"]["ok_del_giro"] and out["d_combinazione_tolta"]["tolte"] == 1
                          and not out["d_combinazione_tolta"]["ancora_nel_file"])
    return out


def prova_orari(df: pd.DataFrame) -> dict:
    """Prova 3: niente candele il sabato né nella pausa; il filtro tiene tutti i minuti della prova (Dukascopy)."""
    t = df.index.asi8
    roma = indice_ns(t).tz_localize("UTC").tz_convert("Europe/Rome")
    ny = indice_ns(t).tz_localize("UTC").tz_convert("America/New_York")
    mr, mn = np.asarray(roma.hour * 60 + roma.minute), np.asarray(ny.hour * 60 + ny.minute)
    out = {"minuti_salvati": int(len(t)),
           "sabato_ora_di_roma": int((np.asarray(roma.dayofweek) == 5).sum()),
           "sabato_ora_di_new_york": int((np.asarray(ny.dayofweek) == 5).sum()),
           "pausa_23_24_di_roma": int(((mr >= 23 * 60)).sum()),
           "pausa_17_18_di_new_york": int(((mn >= 17 * 60) & (mn < 18 * 60)).sum()),
           "venerdi_dopo_le_17_di_new_york": int(((np.asarray(ny.dayofweek) == 4) & (mn >= 17 * 60)).sum()),
           "domenica_prima_delle_18_di_new_york": int(((np.asarray(ny.dayofweek) == 6) & (mn < 18 * 60)).sum()),
           "fuori_dal_filtro": int((~orari_xauusd(t)).sum())}
    out["salvati_ok"] = all(out[k] == 0 for k in out if k != "minuti_salvati")
    # il filtro sui minuti veri della prova (Dukascopy, se ci sono sul PC): quanti ne toglierebbe
    mesi = D.mesi_minuti()
    if mesi:
        X = D.carica_minuti(mesi)
        tx = pd.DatetimeIndex(X.index).as_unit("ns").asi8
        ok = orari_xauusd(tx)
        tolti = indice_ns(tx[~ok])
        out["dukascopy"] = {"mesi": f"{mesi[0]} → {mesi[-1]}", "minuti": int(len(tx)), "tolti_dal_filtro": int((~ok).sum()),
                            "giorni_con_minuti_tolti": sorted({str(x.date()) for x in tolti.tz_localize("UTC").tz_convert("America/New_York")})[:20]}
        # minuti che il filtro lascerebbe aperti ma che nella prova mancano, solo nelle ore intere (non i buchi sparsi)
    # settimana del cambio d'ora sfasato (marzo 2027) e feste in arrivo, su una griglia di minuti 24 ore su 24
    g = np.arange(ns("2027-03-15 00:00"), ns("2027-03-17 00:00"), MIN, dtype=np.int64)
    chiusi = indice_ns(g[~orari_xauusd(g)]).tz_localize("UTC").tz_convert("Europe/Rome")
    out["marzo_2027_pausa_ora_di_roma"] = sorted({x.strftime("%H:%M") for x in chiusi if x.minute == 0})
    feste = []
    for a, b in sorted(map(tuple, intervalli_feste(2026, 2027))):
        if ns("2026-12-01") <= a <= ns("2027-04-30"):
            feste.append(f"{roma_txt(a)} → {roma_txt(b)} (ora di Roma)")
    out["chiusure_festive_prossime"] = feste
    out["passata"] = out["salvati_ok"] and out.get("dukascopy", {}).get("tolti_dal_filtro", 0) == 0
    return out


def prova_chiamate(imp: dict) -> dict:
    """Prova 4: una chiamata vera a Kraken e una a Binance (le ultime 1.000 candele), con la differenza di prezzo."""
    out = {}
    try:
        t0 = time.time()
        kr = scarica_kraken(0)
        out["kraken"] = {"esito": "ok", "secondi": round(time.time() - t0, 2), "candele_chiuse": kr["chiuse"],
                         "senza_scambi": kr["senza_scambi"], "con_scambi": int(len(kr["df"])),
                         "dal_utc": utc_txt(kr["piu_vecchia"]), "al_utc": utc_txt(kr["ultima_chiusa"])}
    except Exception as e:
        out["kraken"] = {"esito": f"errore: {e}"}
        out["passata"] = False
        return out
    try:
        a_ms = (kr["ultima_chiusa"] + MIN) // 1_000_000
        bn, info = scarica_binance(a_ms - 1000 * 60_000, a_ms)
        out["binance"] = {"esito": "ok", **info, "minuti_con_scambi": int(len(bn))}
        out["differenza_binance_kraken_ultime_12_ore"] = differenza_prezzi(bn, kr["df"])
    except Exception as e:
        out["binance"] = {"esito": f"errore: {e} (normale da GitHub: Binance risponde 451 ai server negli Stati Uniti)"}
    out["passata"] = True                       # conta Kraken: Binance serve solo per lo storico iniziale dal PC
    return out


def prova_swap(coppie: int = 20000) -> dict:
    """Prova 6: il calendario dello swap preparato fino al 2040 dà le stesse notti di quello del motore (fino al 2027)."""
    t, p = D.rollover(pd.Timestamp("2011-01-01").value, pd.Timestamp("2027-12-31").value)
    cum = np.r_[0.0, np.cumsum(p)]
    rnd = np.random.default_rng(3)
    a = rnd.integers(ns("2012-01-01"), ns("2027-12-01"), coppie, dtype=np.int64)
    b = a + rnd.integers(0, 30 * D.GIORNO, coppie, dtype=np.int64)
    prima = cum[np.searchsorted(t, b, "right")] - cum[np.searchsorted(t, a, "right")]
    adesso = Mo.notti_swap(a, b)
    return {"coppie_entrata_uscita": int(coppie), "uguali": int((prima == adesso).sum()), "passata": bool((prima == adesso).all())}


def _dukascopy(giorni: int) -> pd.DataFrame | None:
    """Gli ultimi 'giorni' di minuti XAUUSD Dukascopy della prova (solo lettura dei mesi completi)."""
    mesi = D.mesi_minuti()
    if not mesi:
        return None
    servono = max(1, giorni // 28 + 2)
    X = D.carica_minuti(mesi[-servono:])
    X.index = pd.DatetimeIndex(X.index).as_unit("ns")
    X = X[X.index >= X.index[-1] - pd.Timedelta(days=giorni)]
    X["fonte"] = "dukascopy"
    return tieni_orari(X)


def prova_velocita(imp: dict, giorni_lista=(60, 225)) -> dict:
    """Prova 5: tempo di un giro su N giorni di minuti veri della prova (Dukascopy: ogni minuto ha un prezzo, quindi
    più pesante di Kraken). 225 giorni = 45 di storico + circa 6 mesi di gara."""
    X = _dukascopy(max(giorni_lista) + 1)
    if X is None:
        return {"esito": "minuti Dukascopy non presenti: prova saltata"}
    out = {}
    fine = int(X.index[-1].value) + MIN
    for g in giorni_lista:
        df = X[X.index >= pd.Timestamp(fine - g * D.GIORNO)]
        _, partenza = primo_giorno_intero_da(int(df.index[0].value) + GIORNI_STORICO * D.GIORNO)
        q = _imp_prova(imp, partenza)
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            r = giro(tmp, scarica=False, df=df, imp=q, frontiera=fine, adesso=fine, muto=True)
            tot = time.time() - t0
        lente = sorted(((round(v.secondi, 2), k) for k, v in r["esiti"].items()), reverse=True)[:5]
        out[f"{g}_giorni"] = {"minuti": int(len(df)), "partenza_utc": utc_txt(partenza),
                              "operazioni_chiuse": int(len(r["operazioni"])), "secondi_calcolo": round(r["secondi_calcolo"], 1),
                              "secondi_giro_con_file": round(tot, 1), "piu_lente": lente}
    return out


GIORNI_STORICO_PROVA_ORE = 120        # storico prima della finestra nella prova delle «ore sui minuti» (EMA 200 a 4 ore piena)
GIORNI_PROVA_ORE = 28                # finestra dal vivo di quella prova (circa 20 giorni di borsa)
PROVE = ["orari", "chiamate", "swap", "paxg", "radi", "dukascopy", "ore", "controllo", "velocita"]


def prove(cartella: str, giorni: int, tagli: int, veloce: bool, quali: list[str] | None = None):
    imp = leggi_impostazioni(cartella)
    df = leggi_dati(os.path.join(cartella, FILE_DATI))
    vuoi = (lambda k: True) if not quali else (lambda k: k in quali)
    risultati = {}

    def scrivi(chiave):
        log(json.dumps({k: v for k, v in risultati[chiave].items() if k != "per_combinazione"}, ensure_ascii=False))

    if vuoi("orari"):
        log("Prova 3: orari")
        risultati["3_orari"] = prova_orari(df)
        scrivi("3_orari")
    if vuoi("chiamate"):
        log("Prova 4: chiamate vere")
        risultati["4_chiamate"] = prova_chiamate(imp)
        scrivi("4_chiamate")
    if vuoi("swap"):
        risultati["6_swap_fino_al_2040"] = prova_swap()
        log("Prova 6: swap fino al 2040 uguale a quello del motore:", json.dumps(risultati["6_swap_fino_al_2040"], ensure_ascii=False))
    storico_bn = df[df["fonte"] == "binance"]
    dati_prova = storico_bn if len(storico_bn) > 20 * 1000 else df
    n_comb = len(imp["combinazioni"])
    if vuoi("paxg"):
        log(f"Prova 1: dal vivo = prova ({giorni} giorni di calendario a blocchi di 30 minuti, storico Binance PAXG/USDT, "
            f"{n_comb} combinazioni)")
        risultati["1_dal_vivo_uguale_alla_prova"] = prova_dal_vivo(dati_prova, imp, giorni=giorni, etichetta="PAXG Binance")
        scrivi("1_dal_vivo_uguale_alla_prova")
        log(f"Prova 2: niente sguardo al futuro ({tagli} tagli a caso)")
        risultati["2_niente_futuro"] = prova_futuro(dati_prova, imp, tagli=tagli, giorni=giorni)
        scrivi("2_niente_futuro")
    if vuoi("radi"):
        # dati radi come quelli di Kraken (di notte 6 minuti su 10 senza scambi): si tolgono a caso 6 minuti su 10
        rado = dati_prova[np.random.default_rng(11).random(len(dati_prova)) < 0.4]
        log("Prova 1 ter: dal vivo = prova con dati radi come Kraken (6 minuti su 10 tolti a caso)")
        risultati["1_ter_dal_vivo_dati_radi"] = prova_dal_vivo(rado, imp, giorni=giorni, etichetta="PAXG Binance, 6 minuti su 10 tolti")
        scrivi("1_ter_dal_vivo_dati_radi")
        risultati["2_ter_niente_futuro_dati_radi"] = prova_futuro(rado, imp, tagli=tagli, giorni=giorni)
        scrivi("2_ter_niente_futuro_dati_radi")
    if vuoi("dukascopy") and not veloce:
        X = _dukascopy(GIORNI_STORICO + giorni + 1)
        if X is not None:
            log(f"Prova 1 bis: le stesse due prove sui minuti XAUUSD Dukascopy della prova (ultimi {GIORNI_STORICO + giorni} giorni)")
            risultati["1_bis_dal_vivo_su_dukascopy"] = prova_dal_vivo(X, imp, giorni=giorni, etichetta="XAUUSD Dukascopy")
            scrivi("1_bis_dal_vivo_su_dukascopy")
            risultati["2_bis_niente_futuro_su_dukascopy"] = prova_futuro(X, imp, tagli=tagli, giorni=giorni)
            scrivi("2_bis_niente_futuro_su_dukascopy")
    ore = [c for c in imp["combinazioni"] if gruppo_della(c) == "ore_sui_minuti"]
    if vuoi("ore") and not veloce and ore:
        X = _dukascopy(GIORNI_STORICO_PROVA_ORE + GIORNI_PROVA_ORE + 1)
        if X is not None:
            log(f"Prova 1 quater: «ore sui minuti» ({len(ore)} combinazioni) sui minuti Dukascopy con {GIORNI_STORICO_PROVA_ORE} "
                f"giorni di storico prima (EMA 200 a 4 ore già piena) e {GIORNI_PROVA_ORE} giorni dal vivo a blocchi di 30 minuti")
            risultati["1_quater_ore_sui_minuti"] = prova_dal_vivo(X, imp, giorni=GIORNI_PROVA_ORE, combinazioni=ore,
                                                                  etichetta="XAUUSD Dukascopy, ore sui minuti, storico lungo")
            scrivi("1_quater_ore_sui_minuti")
            risultati["2_quater_niente_futuro_ore_sui_minuti"] = prova_futuro(X, imp, tagli=tagli, giorni=GIORNI_PROVA_ORE,
                                                                              combinazioni=ore)
            scrivi("2_quater_niente_futuro_ore_sui_minuti")
    if vuoi("controllo"):
        log("Prova 7: il controllo delle operazioni chiuse se ne accorge (riga cambiata, riga sparita, file di prima)")
        risultati["7_controllo_chiuse"] = prova_controllo(dati_prova, imp, giorni=giorni)
        scrivi("7_controllo_chiuse")
    if vuoi("velocita") and not veloce:
        log("Prova 5: velocità (minuti Dukascopy della prova, 60 giorni e 45 + 180 giorni)")
        risultati["5_velocita"] = prova_velocita(imp)
        scrivi("5_velocita")
    passate = {k: v.get("passata", v.get("salvati_ok")) for k, v in risultati.items() if isinstance(v, dict)}
    log("RIEPILOGO:", json.dumps(passate, ensure_ascii=False))
    return risultati


# ================================================================================================ main
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Gara al minuto dell'oro (soldi finti)")
    ap.add_argument("--solo-calcolo", action="store_true", help="rifà i conti senza scaricare")
    ap.add_argument("--solo-dati", action="store_true", help="scarica da Kraken e salva, senza conti")
    ap.add_argument("--prova", action="store_true", help="lancia le prove")
    ap.add_argument("--prova-giorni", type=int, default=14, help="giorni di calendario (14 = circa 10 giorni di borsa)")
    ap.add_argument("--prova-tagli", type=int, default=40)
    ap.add_argument("--prova-veloce", action="store_true", help="prove senza la misura dei tempi")
    ap.add_argument("--prova-uscita", default="", help="file JSON dove salvare i numeri delle prove")
    ap.add_argument("--prova-quali", default="", help="solo alcune prove, separate da virgole: " + ",".join(PROVE))
    ap.add_argument("--inizializza", action="store_true", help="scarica lo storico iniziale (una volta sola)")
    ap.add_argument("--giorni", type=int, default=GIORNI_STORICO)
    ap.add_argument("--forza", action="store_true")
    ap.add_argument("--aggiorna-varianti", action="store_true")
    ap.add_argument("--cartella", default=QUI, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inizializza:
        inizializza(a.cartella, a.giorni, a.forza)
        return 0
    if a.aggiorna_varianti:
        aggiorna_varianti(a.cartella)
        return 0
    if a.prova:
        quali = [x.strip() for x in a.prova_quali.split(",") if x.strip()] or None
        if quali and set(quali) - set(PROVE):
            raise SystemExit(f"prove sconosciute: {sorted(set(quali) - set(PROVE))}; si può scegliere fra {PROVE}")
        r = prove(a.cartella, a.prova_giorni, a.prova_tagli, a.prova_veloce, quali)
        if a.prova_uscita:
            with open(a.prova_uscita, "w", encoding="utf-8") as h:
                json.dump(_pulisci(r), h, ensure_ascii=False, indent=1)
        ok = all(v.get("passata", v.get("salvati_ok", True)) is not False for v in r.values() if isinstance(v, dict))
        return 0 if ok else 2
    if a.solo_dati:
        imp = leggi_impostazioni(a.cartella)
        f_stato = os.path.join(a.cartella, FILE_STATO)
        prec = leggi_json(f_stato) or {}
        df = leggi_dati(os.path.join(a.cartella, FILE_DATI))
        visto = ns(prec["ultimo_minuto_visto_utc"]) if prec.get("ultimo_minuto_visto_utc") else int(df.index[-1].value)
        kr = scarica_kraken(visto // 1_000_000_000)
        nuove = tieni_orari(kr["df"])
        nuove = nuove[nuove.index > df.index[-1]]
        buchi = list(prec.get("buchi") or [])
        if kr["piu_vecchia"] and kr["piu_vecchia"] > visto + MIN:
            g = np.arange(visto + MIN, kr["piu_vecchia"], MIN, dtype=np.int64)
            buchi.append({"dal_utc": utc_txt(visto + MIN), "al_utc": utc_txt(kr["piu_vecchia"] - MIN), "minuti": int(len(g)),
                          "minuti_di_borsa": int(orari_xauusd(g).sum())})
        if len(nuove):
            scrivi_dati(os.path.join(a.cartella, FILE_DATI), pd.concat([df, nuove]))
        prec.update({"ultimo_minuto_visto_utc": utc_txt(max(visto, kr["ultima_chiusa"] or 0)), "buchi": buchi})
        scrivi_json(f_stato, prec)
        log(f"Kraken: {len(nuove)} minuti nuovi salvati (imp. partenza {imp['partenza_utc']} UTC)")
        return 0
    r = giro(a.cartella, scarica=not a.solo_calcolo)
    return 0 if r["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
