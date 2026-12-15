"""CENTRO DI CONTROLLO — server locale (raggiungibile solo da questo PC) con dati dal vivo.

Cosa fa finché resta aperto:
  - ogni minuto legge i prezzi pubblici di Kraken (bitcoin, ether, solana, oro in token PAXG);
  - ogni 5 minuti aggiorna le candele da 1 ora e da 1 giorno e le salva in centro/dati (solo in aggiunta);
  - ogni minuto rifà i conti dell'ARENA: tutte le strategie con soldi finti, da oggi in avanti, con
    budget da 100, 1.000, 10.000 e 100.000 euro;
  - all'avvio calcola lo STORICO di ogni strategia (dal 2018, o da luglio 2021 per quelle a 1 ora).
La pagina è http://127.0.0.1:8787 . Niente account, niente chiavi, niente ordini veri.

Uso: python -B centro/server.py        (oppure doppio clic su centro/avvia_centro.bat)
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd

QUI = os.path.dirname(os.path.abspath(__file__))
RADICE = os.path.dirname(QUI)
sys.path.insert(0, RADICE)

from centro import arena as A  # noqa: E402
from torneo import strategie_oro_tf as SOT  # noqa: E402

CONFIG = json.load(open(os.path.join(QUI, "config_centro.json"), encoding="utf-8"))
CACHE = os.path.join(QUI, "dati")
os.makedirs(CACHE, exist_ok=True)
BUDGET = (100, 1_000, 10_000, 100_000)
DURATA = {"1h": pd.Timedelta(hours=1), "1d": pd.Timedelta(days=1)}


class Stato:
    def __init__(self):
        self.lock = threading.Lock()
        self.prezzi = {}
        self.chiusi = {"1h": {}, "1d": {}}
        self.correnti = {"1h": {}, "1d": {}}
        self.arena = {}
        self.storico = {}
        self.candele_storiche = {}
        self.errori = []
        self.agg_prezzi = None
        self.agg_candele = None
        self.agg_arena = None
        self.pronto_storico = False
        self.secondi_calcolo = None
        self.prossimo = None
        self.fase = "mi collego a Kraken"      # cosa sta facendo adesso (la pagina lo mostra durante l'avvio)

    def errore(self, msg: str):
        with self.lock:
            self.errori = ([{"quando": _ora_iso(), "messaggio": msg}] + self.errori)[:20]
        print("ERRORE:", msg, flush=True)


S = Stato()


def _ora_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _riprova(fn, *args, tentativi: int = 3, **kw):
    """Kraken a volte risponde «troppe richieste» o non risponde in tempo: riprova con pause crescenti."""
    for i in range(tentativi):
        try:
            return fn(*args, **kw)
        except Exception:  # noqa: BLE001
            if i == tentativi - 1:
                raise
            time.sleep(3 * (i + 1))


def _ora_iso() -> str:
    """Adesso, con il fuso orario scritto: la pagina mostra l'ora giusta anche quando i conti
    li fa GitHub (che lavora in ora UTC)."""
    return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")


def _leggi_cache(m: str, tf: str) -> pd.DataFrame:
    p = os.path.join(CACHE, f"{m}_{tf}.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"], dtype=float)
    return pd.read_csv(p, index_col="tempo", parse_dates=["tempo"]).astype(float)


def aggiorna_candele(ex) -> None:
    adesso = _ora_utc()
    n, fatti = 2 * len(A.MERCATI), 0
    for tf in ("1h", "1d"):
        for m, simbolo in A.MERCATI.items():
            fatti += 1
            S.fase = f"scarico le candele di bitcoin, ether, solana e oro ({fatti} di {n})"
            righe = _riprova(ex.fetch_ohlcv, simbolo, tf, limit=720)
            df = pd.DataFrame(righe, columns=["t", "open", "high", "low", "close", "volume"])
            df.index = pd.DatetimeIndex(pd.to_datetime(df["t"], unit="ms"), name="tempo")
            df = df[["open", "high", "low", "close", "volume"]].astype(float)
            chiuse = df[df.index + DURATA[tf] <= adesso]
            in_corso = df[df.index + DURATA[tf] > adesso]
            vecchio = _leggi_cache(m, tf)
            nuove = chiuse[~chiuse.index.isin(vecchio.index)]
            tutto = pd.concat([vecchio, nuove]).sort_index() if len(vecchio) else nuove
            if len(nuove):
                tutto.to_csv(os.path.join(CACHE, f"{m}_{tf}.csv"), index_label="tempo")
            corrente = None
            if len(in_corso):
                r = in_corso.iloc[-1]
                corrente = {"tempo": in_corso.index[-1], "open": float(r["open"]), "high": float(r["high"]),
                            "low": float(r["low"]), "close": float(r["close"]), "volume": float(r["volume"])}
            with S.lock:
                S.chiusi[tf][m] = tutto
                S.correnti[tf][m] = corrente
            time.sleep(0.6)
    aggiorna_liquidita()
    S.agg_candele = _ora_iso()


_TASSI = {"giorno": None, "tassi": None}


def tassi_estr() -> list:
    """€STR (tasso interbancario overnight dell'euro): lo storico è nel file del centro, gli ultimi giorni arrivano
    dall'API pubblica della BCE una volta al giorno; se non risponde si tiene l'ultimo valore noto."""
    oggi = _ora_utc().date()
    if _TASSI["giorno"] == oggi and _TASSI["tassi"]:
        return _TASSI["tassi"]
    tassi = json.load(open(os.path.join(QUI, "estr.json"), encoding="utf-8"))["tassi"]
    try:
        import csv
        import io
        import urllib.request
        url = "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?lastNObservations=40&format=csvdata"
        req = urllib.request.Request(url, headers={"User-Agent": "centro-trading (soldi finti)"})
        testo = urllib.request.urlopen(req, timeout=20).read().decode("utf-8")
        ultimo = tassi[-1][0]
        for r in csv.DictReader(io.StringIO(testo)):
            if r.get("TIME_PERIOD", "") > ultimo and r.get("OBS_VALUE"):
                tassi.append([r["TIME_PERIOD"], float(r["OBS_VALUE"])])
    except Exception as e:  # noqa: BLE001
        S.errore(f"€STR dalla BCE non raggiungibile, uso l'ultimo noto: {type(e).__name__}")
    _TASSI.update(giorno=oggi, tassi=tassi)
    return tassi


def aggiorna_liquidita() -> None:
    liq = A.candele_liquidita(tassi_estr())
    with S.lock:
        S.chiusi["1d"]["LIQ"] = liq
        S.correnti["1d"]["LIQ"] = None


_YAHOO = {"ultimo": 0.0}


def scarica_yahoo(simbolo: str, periodo: str = "3y") -> pd.DataFrame:
    """Candele giornaliere da Yahoo (API pubblica dei grafici), prezzi aggiustati per dividendi e frazionamenti.
    Le date sono giorni di borsa (mezzanotte, senza fuso), come le candele giornaliere di Kraken."""
    import urllib.parse
    import urllib.request
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(simbolo)}?range={periodo}"
           "&interval=1d&events=div%2Csplits&includeAdjustedClose=true")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0"})
    j = json.load(urllib.request.urlopen(req, timeout=30))["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    df = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(j["timestamp"], unit="s").normalize()).astype(float)
    adj = (j["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    if adj is not None:
        k = pd.Series(adj, index=df.index, dtype=float) / df["close"]
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * k
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
    df["open"] = df["open"].fillna(df["close"])
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)
    df["volume"] = df["volume"].fillna(0.0)
    df.index.name = "tempo"
    return df


def aggiorna_yahoo(forza: bool = False) -> None:
    """ETF e indici della gara (A.MERCATI_YAHOO): al massimo ogni 30 minuti; solo candele a borsa chiusa (la candela
    di oggi entra dopo l'ora di chiusura in A.CHIUSURA_UTC). Se Yahoo non risponde si usano le candele salvate."""
    if not A.MERCATI_YAHOO or (not forza and time.time() - _YAHOO["ultimo"] < 1800):
        return
    adesso = _ora_utc()
    for m, simbolo in A.MERCATI_YAHOO.items():
        vecchio = _leggi_cache(m, "1d")
        tutto = vecchio
        try:
            df = scarica_yahoo(simbolo)
            if len(df) and df.index[-1].date() >= adesso.date() and adesso.hour < A.CHIUSURA_UTC.get(simbolo, 22):
                df = df.iloc[:-1]                       # la candela di oggi non è ancora chiusa
            tutto = pd.concat([vecchio[~vecchio.index.isin(df.index)], df]).sort_index() if len(vecchio) else df
            tutto.to_csv(os.path.join(CACHE, f"{m}_1d.csv"), index_label="tempo")
        except Exception as e:  # noqa: BLE001
            S.errore(f"Yahoo {simbolo} non raggiungibile, uso le candele salvate: {type(e).__name__}")
        if len(tutto):
            with S.lock:
                S.chiusi["1d"][m] = tutto
                S.correnti["1d"][m] = None
        time.sleep(0.5)
    _YAHOO["ultimo"] = time.time()


def aggiorna_tasso_reale() -> None:
    """Tasso reale USA a 10 anni, mercato di solo segnale di v_oro_fattori_1g (torneo/strategie_oro_tf.py): Tesoro
    USA, riserva FRED, senza chiave. Cache in centro/dati/TASSO_REALE_USA_1d.csv: i giorni salvati non si riscrivono
    mai; si scarica solo se manca l'ultimo giorno lavorativo. Se le fonti non rispondono resta la cache."""
    try:
        df, errore = SOT.tasso_per_la_gara(CACHE)
    except Exception as e:  # noqa: BLE001
        S.errore(f"tasso reale USA non raggiungibile e nessuna cache: {type(e).__name__}")
        return
    if errore:
        S.errore(f"tasso reale USA non raggiungibile, uso quello salvato: {errore[:120]}")
    with S.lock:
        S.chiusi["1d"][SOT.TASSO] = df
        S.correnti["1d"][SOT.TASSO] = None


def aggiorna_monete(ex) -> None:
    """Candele giornaliere delle monete del profilo 5 (solo quelle quotate in euro su Kraken)."""
    adesso = _ora_utc()
    if not ex.markets:
        S.fase = "leggo l'elenco delle monete in euro su Kraken"
        _riprova(ex.load_markets)
    da_fare = [(m, simbolo) for m, simbolo in A.MERCATI_ALT.items() if simbolo in ex.markets and m not in A.MERCATI]
    for i, (m, simbolo) in enumerate(da_fare, 1):
        S.fase = f"scarico le monete del profilo 5 ({i} di {len(da_fare)})"
        try:
            righe = _riprova(ex.fetch_ohlcv, simbolo, "1d", limit=720)
        except Exception as e:  # noqa: BLE001
            S.errore(f"candele {simbolo}: {type(e).__name__}")
            continue
        df = pd.DataFrame(righe, columns=["t", "open", "high", "low", "close", "volume"])
        df.index = pd.DatetimeIndex(pd.to_datetime(df["t"], unit="ms"), name="tempo")
        df = df[["open", "high", "low", "close", "volume"]].astype(float)
        chiuse = df[df.index + DURATA["1d"] <= adesso]
        in_corso = df[df.index + DURATA["1d"] > adesso]
        vecchio = _leggi_cache(m, "1d")
        nuove = chiuse[~chiuse.index.isin(vecchio.index)]
        tutto = pd.concat([vecchio, nuove]).sort_index() if len(vecchio) else nuove
        if len(nuove):
            tutto.to_csv(os.path.join(CACHE, f"{m}_1d.csv"), index_label="tempo")
        corrente = None
        if len(in_corso):
            r = in_corso.iloc[-1]
            corrente = {"tempo": in_corso.index[-1], "open": float(r["open"]), "high": float(r["high"]),
                        "low": float(r["low"]), "close": float(r["close"]), "volume": float(r["volume"])}
        with S.lock:
            S.chiusi["1d"][m] = tutto
            S.correnti["1d"][m] = corrente
        time.sleep(0.6)
    disponibili = [m for m in A.MERCATI_ALT if m in S.chiusi["1d"] and len(S.chiusi["1d"][m])]
    for s in A.STRATEGIE:
        if s["id"] == "p5":
            s["mercati"] = ["BTC_EUR"] + [m for m in disponibili if m != "BTC_EUR"]


def aggiorna_prezzi(ex) -> None:
    t = _riprova(ex.fetch_tickers, list(A.MERCATI.values()))
    inverso = {v: k for k, v in A.MERCATI.items()}
    with S.lock:
        for simbolo, x in t.items():
            m = inverso.get(simbolo)
            if not m or x.get("last") is None:
                continue
            S.prezzi[m] = {"prezzo": float(x["last"]), "variazione_24h": x.get("percentage"),
                           "nome": A.NOMI_MERCATI[m]}
            # il prezzo di adesso diventa la chiusura provvisoria della candela in corso
            for tf in ("1h", "1d"):
                c = S.correnti[tf].get(m)
                if c:
                    c["close"] = float(x["last"])
                    c["high"] = max(c["high"], float(x["last"]))
                    c["low"] = min(c["low"], float(x["last"]))
    S.agg_prezzi = _ora_iso()


def ricalcola_arena() -> None:
    t0 = time.time()
    with S.lock:
        chiusi = {tf: dict(v) for tf, v in S.chiusi.items()}
        correnti = {tf: {m: (dict(c) if c else None) for m, c in v.items()} for tf, v in S.correnti.items()}
    if any(len(chiusi["1d"].get(m, [])) < 400 for m in ("BTC_EUR", "ORO_EUR")):
        return
    partenza = pd.Timestamp(CONFIG["partenza"])
    nuova = {}
    for b in BUDGET:
        nuova[b] = {}
        for s in A.STRATEGIE:
            if any(len(chiusi[s["tf"]].get(m, [])) == 0 for m in s["mercati"]):
                continue            # dati non ancora scaricati (es. monete del profilo 5 all'avvio): entra al giro dopo
            try:
                nuova[b][s["id"]] = A.esegui(s, chiusi, correnti, partenza, float(b))
            except Exception as e:  # noqa: BLE001
                S.errore(f"arena {s['id']}: {type(e).__name__}: {e}")
    try:
        prossimo = A.prossimo_passo(chiusi)
    except Exception as e:  # noqa: BLE001
        prossimo = None
        S.errore(f"prossimo passo: {e}")
    with S.lock:
        S.arena = nuova
        S.prossimo = prossimo
        S.agg_arena = _ora_iso()
        S.secondi_calcolo = round(time.time() - t0, 1)


def calcola_storico(con_giri: bool = False) -> None:
    """con_giri (15/12/2026): anche le operazioni chiuse col loro perché, per centro/prepara_storico.py."""
    try:
        from torneo.gara import carica_giornalieri, leggi
        d = carica_giornalieri()
        d["LIQ"] = A.candele_liquidita(tassi_estr())
        for m, simbolo in A.MERCATI_YAHOO.items():     # ETF e indici: storia completa (frazionamenti corretti)
            try:
                from torneo import banco
                d[m] = banco.yahoo(simbolo)[0]
            except Exception:  # noqa: BLE001
                d[m] = scarica_yahoo(simbolo, "max")
        orari = {"BTC_EUR": leggi(os.path.join(RADICE, "dati", "BTC-EUR_1h.csv"))}
        try:                                    # oro a 1 ora: XAU/EUR di Dukascopy dal 2021 (solo sul PC)
            orari["ORO_EUR"] = SOT.orari_storici()
            d[SOT.TASSO] = SOT.tasso_per_la_gara(CACHE)[0]
        except Exception as e:  # noqa: BLE001
            S.errore(f"storico dell'oro a 1 ora non pronto: {type(e).__name__}")
        for s in A.STRATEGIE:
            try:
                r = A.storico(s, d, orari, con_giri=con_giri)
                with S.lock:
                    S.storico[s["id"]] = r
            except Exception as e:  # noqa: BLE001
                S.errore(f"storico {s['id']}: {type(e).__name__}: {e}")
        for m in ("BTC_EUR", "ORO_EUR"):
            df = d[m].loc["2018-01-01":]
            S.candele_storiche[m] = [[int(t.timestamp()), round(r.open, 2), round(r.high, 2), round(r.low, 2), round(r.close, 2)]
                                     for t, r in df.iterrows()]
    except Exception as e:  # noqa: BLE001
        S.errore(f"storico: {type(e).__name__}: {e}")
    S.pronto_storico = True


def ciclo() -> None:
    import ccxt
    ex = ccxt.kraken({"enableRateLimit": True, "timeout": 20000})
    ultima_candela = 0.0
    ultime_monete = 0.0
    while True:
        try:
            if time.time() - ultima_candela >= CONFIG["aggiorna_candele_s"]:
                aggiorna_candele(ex)
                aggiorna_yahoo()            # ETF e indici: da sola si limita a una volta ogni 30 minuti
                aggiorna_tasso_reale()      # tasso reale USA di v_oro_fattori_1g: solo se manca un giorno
                ultima_candela = time.time()
            S.fase = "leggo i prezzi e calcolo l'arena"
            aggiorna_prezzi(ex)
            ricalcola_arena()
            # le ~45 monete del profilo 5 (un'ora di validità) vengono DOPO: così all'avvio
            # le altre strategie compaiono in ~20 secondi invece di aspettare tutte le monete
            if time.time() - ultime_monete >= 3600:
                aggiorna_monete(ex)
                ultime_monete = time.time()
                S.fase = "leggo i prezzi e calcolo l'arena"
                aggiorna_prezzi(ex)
                ricalcola_arena()
        except Exception as e:  # noqa: BLE001
            S.errore(f"aggiornamento: {type(e).__name__}: {str(e)[:200]}")
        S.fase = None
        time.sleep(CONFIG["aggiorna_prezzi_s"])


# ------------------------------------------------------------------------------------------- risposte
def _num(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _curva_giornaliera(equity: list, capitale: float) -> list:
    """Il conto di una strategia giorno per giorno (ultimo valore di ogni giorno UTC), come rendimento
    dalla partenza: serve al grafico «la gara giorno per giorno»."""
    giorni = {}
    for t, v in equity or []:
        giorni[int(t) // 86400 * 86400] = v
    return [[g, round(v / capitale - 1.0, 4)] for g, v in sorted(giorni.items())]


GIRI_MAX = 40      # operazioni chiuse per strategia nel file della pagina (le più recenti)


def riassunto(budget: int) -> dict:
    with S.lock:
        arena = S.arena.get(budget, {})
        righe = []
        for s in A.STRATEGIE:
            r = arena.get(s["id"])
            if not r:
                continue
            ultimo = r["ordini"][-1] if r["ordini"] else None
            righe.append({"id": s["id"], "nome": s["nome"], "gruppo": s["gruppo"], "tf": s["tf"], "origine": s["origine"],
                          "descrizione": s["descrizione"], "valore": r["valore"], "rendimento": r["rendimento"],
                          "pesi": r["pesi"], "n_ordini": len(r["ordini"]), "ultimo_ordine": ultimo,
                          "costi": r.get("costi", 0.0), "curva": _curva_giornaliera(r.get("equity"), float(budget)),
                          # ultimi ordini, per il diario «cosa è successo» dell'app (2026-12-06)
                          "ordini_recenti": [{"t": o["tempo"], "m": o["mercato"], "lato": o["lato"],
                                              "prezzo": round(float(o["prezzo"]), 2), "eur": round(float(o["importo_eur"]), 2),
                                              "prima": round(float(o["peso_prima"]), 3), "dopo": round(float(o["peso_dopo"]), 3),
                                              "cosa": o.get("cosa", ""), "motivo": o.get("motivo", "")}
                                             for o in r["ordini"][-12:]],
                          # 6/12/2026: tutte le operazioni con il loro perché, e i giorni senza operazioni
                          "operazioni": [{"t": o["tempo"], "m": o["mercato"], "lato": o["lato"],
                                          "prezzo": round(float(o["prezzo"]), 2), "eur": round(float(o["importo_eur"]), 2),
                                          "costo": round(float(o.get("costo_eur", 0.0)), 2),
                                          "prima": round(float(o["peso_prima"]), 3), "dopo": round(float(o["peso_dopo"]), 3),
                                          "cosa": o.get("cosa", ""), "motivo": o.get("motivo", "")}
                                         for o in r["ordini"][-80:]],
                          # 15/12/2026: le operazioni chiuse dalla partenza, con risultato prima e dopo i costi, costi,
                          # swap e perché (la liquidità all'€STR non è un'operazione: resta fuori)
                          "giri": [A.giro_breve(g) for g in r.get("giri") or []
                                   if g["mercato"] not in ("LIQ", "QQQ_USD")][-GIRI_MAX:],
                          "racconto": r.get("racconto") or {}})
        avvisi = []
        adesso = _ora_utc()
        for tf, limite, nome in (("1d", pd.Timedelta(hours=26), "giornaliere"), ("1h", pd.Timedelta(hours=2), "orarie")):
            df = S.chiusi[tf].get("BTC_EUR")
            if df is not None and len(df) and adesso - (df.index[-1] + DURATA[tf]) > limite:
                avvisi.append(f"Candele {nome} vecchie: l'ultima chiusa è del {df.index[-1]} (UTC). Le decisioni aspettano dati nuovi.")
        return {"adesso": _ora_iso(), "partenza": CONFIG["partenza"], "fine_prova": CONFIG.get("fine_prova"),
                "prossimo_passo": S.prossimo, "avvisi_dati": avvisi,
                "budget": budget, "prezzi": S.prezzi, "arena": righe, "errori": S.errori[:5],
                "aggiornato": {"prezzi": S.agg_prezzi, "candele": S.agg_candele, "arena": S.agg_arena},
                "secondi_calcolo": S.secondi_calcolo, "storico_pronto": S.pronto_storico, "fase": S.fase,
                "strategie": [{k: s[k] for k in ("id", "nome", "gruppo", "tf", "origine", "descrizione", "mercati")}
                              for s in A.STRATEGIE]}


def storico_tutte() -> dict:
    """Il valore giorno per giorno dello storico di tutte le strategie, in un solo file leggero: la pagina ci
    calcola rendimento, calo e mesi per qualunque periodo scelto, e il confronto tra le strategie."""
    with S.lock:
        out = {}
        for s in A.STRATEGIE:
            r = S.storico.get(s["id"]) or {}
            if r.get("giorni"):
                out[s["id"]] = {"inizio": r.get("inizio"), **r["giorni"]}
        return {"strategie": out, "pronto": S.pronto_storico}


def leggi_json(*parti):
    p = os.path.join(RADICE, *parti)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


class Gestore(BaseHTTPRequestHandler):
    def _invia(self, corpo: bytes, tipo: str, codice: int = 200):
        self.send_response(codice)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def _json(self, obj, codice=200):
        self._invia(json.dumps(obj, ensure_ascii=False, default=_num).encode("utf-8"), "application/json; charset=utf-8", codice)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        budget = int(q.get("budget", 100)) if q.get("budget", "100").isdigit() else 100
        budget = budget if budget in BUDGET else 100
        try:
            if u.path in ("/", "/index.html"):
                self._invia(open(os.path.join(QUI, "index.html"), "rb").read(), "text/html; charset=utf-8")
            elif u.path == "/api/stato":
                self._json(riassunto(budget))
            elif u.path == "/api/arena":
                with S.lock:
                    r = S.arena.get(budget, {}).get(q.get("id", ""))
                self._json(r or {}, 200 if r else 404)
            elif u.path == "/api/storico":
                with S.lock:
                    r = S.storico.get(q.get("id", ""))
                self._json(r or {"in_calcolo": not S.pronto_storico}, 200)
            elif u.path == "/api/storico_tutte":
                self._json(storico_tutte())
            elif u.path == "/api/candele":
                m, tf = q.get("mercato", "BTC_EUR"), q.get("tf", "1h")
                with S.lock:
                    df = S.chiusi.get(tf, {}).get(m)
                    c = S.correnti.get(tf, {}).get(m)
                righe = [] if df is None else [[int(t.timestamp()), r.open, r.high, r.low, r.close]
                                               for t, r in df.tail(720 if tf == "1h" else 400).iterrows()]
                if c:
                    righe.append([int(pd.Timestamp(c["tempo"]).timestamp()), c["open"], c["high"], c["low"], c["close"]])
                self._json(righe)
            elif u.path == "/api/candele_storiche":
                self._json(S.candele_storiche.get(q.get("mercato", "BTC_EUR"), []))
            elif u.path == "/api/info":
                self._json({"budget": leggi_json("torneo", "risultati", "budget.json"),
                            "miglioramenti": leggi_json("torneo", "risultati", "miglioramenti.json"),
                            "miglioramenti2": leggi_json("torneo", "risultati", "miglioramenti2.json"),
                            "contenuti": leggi_json("centro", "contenuti.json")})
            else:
                self._invia(b"Pagina non trovata", "text/plain; charset=utf-8", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"errore": str(e)}, 500)

    def log_message(self, *args):
        pass


def _storico_dopo_arena() -> None:
    """Lo storico impegna il processore per circa un minuto: parte dopo la prima arena (al massimo dopo
    90 secondi), così all'avvio prezzi e gara dal vivo arrivano prima."""
    for _ in range(180):
        if S.agg_arena:
            break
        time.sleep(0.5)
    calcola_storico()


def gia_acceso(porta: int) -> bool:
    """True se sulla porta risponde già un centro (per esempio quello partito in automatico all'accensione)."""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", porta), timeout=1):
            return True
    except OSError:
        return False


def main():
    porta = int(CONFIG["porta"])
    if gia_acceso(porta):
        url = f"http://127.0.0.1:{porta}"
        print(f"Il centro è già acceso (di solito dall'avvio automatico): la pagina è {url}", flush=True)
        if "--senza-browser" not in sys.argv:
            webbrowser.open(url)
        sys.exit(3)                 # 3 = «già acceso»: avvio_automatico.bat non riprova
    threading.Thread(target=ciclo, daemon=True).start()
    threading.Thread(target=_storico_dopo_arena, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", porta), Gestore)
    url = f"http://127.0.0.1:{porta}"
    print(f"Centro di controllo su {url}  (chiudi questa finestra per fermarlo)", flush=True)
    if "--senza-browser" not in sys.argv:
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
