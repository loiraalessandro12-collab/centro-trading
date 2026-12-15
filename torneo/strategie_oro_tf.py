"""Strategie sull'oro da 1 ora in su per la gara, fuori concorso dal 15/12/2026 (ricerca/oro_in_gara_2026-12-15).

PARTE 1, generata da ricerca/oro_in_gara_2026-12-15/genera_copia.py (non cambiarla a mano): copia CONGELATA della
logica scritta dall'altra chat in torneo/oro_minuti/ (dati.py, motore.py e strategie.py del 15/12/2026; impronte
sha256 sotto). La gara non importa niente da torneo/oro_minuti/: se l'altra chat cambia i suoi file, qui non cambia
niente. Cambi rispetto all'originale, segnati «GARA» nel codice:
  - Candele: parametro allinea ("borsa" = come l'originale, 4 ore dalle 17:00 di New York; "utc" = confini
    00/04/08/12/16/20 UTC, quello della gara);
  - esegui: ogni operazione porta anche l'intenzione da cui nasce (k) e il tipo d'ordine (0 mercato, 1 in attesa);
  - fred() non legge più un file: la serie del tasso reale arriva dalla gara (vedi la parte 2).
PARTE 2 (dal segno ADATTAMENTO ALLA GARA): calendario dell'oro vero, candela fantasma, operazioni -> pesi della gara,
elenco delle combinazioni, frasi per centro/motivi.py. Le decisioni sono spiegate lì.

Impronte dei file copiati: dati.py c93206510a3cc5ea, motore.py ce90dab63385af7d, strategie.py c6d6fa2cd00f449d
"""
from __future__ import annotations

import io
import os
import sys
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

D = sys.modules[__name__]        # il codice copiato chiama dati.xxx come D.xxx: qui è tutto in questo file



# ========================================================================================== copia da torneo/oro_minuti/dati.py
MIN = 60_000_000_000                     # un minuto in nanosecondi
ORA = 60 * MIN
GIORNO = 1440 * MIN
class Base:
    """Le candele su cui si esegue (minuti, ore o giorni) con le informazioni d'orario già calcolate."""

    def __init__(self, df: pd.DataFrame, passo_min: int, nome: str):
        self.nome = nome
        self.passo_min = passo_min
        self.passo = passo_min * MIN
        self.t = df.index.values.astype("datetime64[ns]").astype(np.int64)
        self.o = df["open"].to_numpy(float)
        self.h = df["high"].to_numpy(float)
        self.l = df["low"].to_numpy(float)
        self.c = df["close"].to_numpy(float)
        self.v = df["volume"].to_numpy(float)
        self.n = len(self.t)
        idx = pd.DatetimeIndex(df.index).tz_localize("UTC")
        ny = idx.tz_convert("America/New_York")
        lon = idx.tz_convert("Europe/London")
        self.ny_min = (ny.hour * 60 + ny.minute).to_numpy(np.int32)
        self.lon_min = (lon.hour * 60 + lon.minute).to_numpy(np.int32)
        if passo_min >= 1440:
            # giornaliero lungo: il giorno di borsa è la data UTC (domenica già unita al lunedì)
            data = pd.DatetimeIndex(df.index).normalize()
            self.giorno = data.values.astype("datetime64[D]").astype(np.int64)
            self.inizio_giorno = data.values.astype("datetime64[ns]").astype(np.int64)
            self.dow = data.dayofweek.to_numpy(np.int32)
        else:
            g = (ny + pd.Timedelta(hours=7)).normalize()          # data del giorno di borsa (17:00 NY → mezzanotte)
            self.giorno = g.tz_localize(None).values.astype("datetime64[D]").astype(np.int64)
            self.inizio_giorno = (g - pd.Timedelta(hours=7)).tz_convert("UTC").tz_localize(None).values.astype(
                "datetime64[ns]").astype(np.int64)
            self.dow = g.dayofweek.to_numpy(np.int32)            # giorno della settimana del giorno di borsa
        self.min_giorno = ((self.t - self.inizio_giorno) // MIN).astype(np.int64)
        self.settimana = self.giorno - self.dow                  # lunedì della settimana di borsa
        self._ny_idx = ny

    def i_da(self, t: int | np.ndarray) -> np.ndarray:
        """Indice della prima candela che comincia a t o dopo."""
        return np.searchsorted(self.t, t, "left")

    def da_a(self, a: str | None = None, b: str | None = None) -> "Base":
        """Copia ristretta fra due date (stringhe 'AAAA-MM-GG'); serve alle prove veloci."""
        m = np.ones(self.n, bool)
        if a:
            m &= self.t >= pd.Timestamp(a).value
        if b:
            m &= self.t < pd.Timestamp(b).value
        df = pd.DataFrame({"open": self.o[m], "high": self.h[m], "low": self.l[m], "close": self.c[m],
                           "volume": self.v[m]}, index=pd.to_datetime(self.t[m]))
        return Base(df, self.passo_min, self.nome)

class Candele:
    """Candele di un timeframe costruite dalla base. start/fine in ns UTC; la candela si può usare da 'fine'."""

    def __init__(self, base: Base, tf_min: int, allinea: str = "borsa"):  # GARA: allinea "borsa" o "utc"
        self.tf_min = tf_min
        if tf_min <= base.passo_min:                   # stessa risoluzione della base
            self.prima = np.arange(base.n)
            self.ultima = np.arange(base.n)
            self.start = base.t.copy()
            self.fine = base.t + base.passo
            self.o, self.h, self.l, self.c, self.v = base.o, base.h, base.l, base.c, base.v
            self.giorno = base.giorno
            self.mappa = np.arange(base.n)
        else:
            chiave = ((base.t // (tf_min * MIN)) if allinea == "utc"            # GARA: confini UTC (4 ore 00/04/08/...)
                      else (base.giorno * 10_000 + base.min_giorno // tf_min))
            cambi = np.flatnonzero(np.diff(chiave)) + 1
            prima = np.r_[0, cambi]
            ultima = np.r_[cambi, base.n] - 1
            self.prima, self.ultima = prima, ultima
            self.o = base.o[prima]
            self.c = base.c[ultima]
            self.h = np.maximum.reduceat(base.h, prima)
            self.l = np.minimum.reduceat(base.l, prima)
            self.v = np.add.reduceat(base.v, prima)
            self.start = ((chiave[prima] * tf_min * MIN) if allinea == "utc"     # GARA
                          else (base.inizio_giorno[prima] + (base.min_giorno[prima] // tf_min) * tf_min * MIN))
            self.fine = self.start + tf_min * MIN
            self.giorno = base.giorno[prima]
            self.mappa = np.repeat(np.arange(len(prima)), ultima - prima + 1)
        self.n = len(self.start)
        st = pd.DatetimeIndex(self.start).tz_localize("UTC")
        ny = st.tz_convert("America/New_York")
        lon = st.tz_convert("Europe/London")
        fn = pd.DatetimeIndex(self.fine).tz_localize("UTC")
        self.ny_min = (ny.hour * 60 + ny.minute).to_numpy(np.int32)
        self.lon_min = (lon.hour * 60 + lon.minute).to_numpy(np.int32)
        fny = fn.tz_convert("America/New_York")
        flon = fn.tz_convert("Europe/London")
        self.fine_ny_min = (fny.hour * 60 + fny.minute).to_numpy(np.int32)
        self.fine_lon_min = (flon.hour * 60 + flon.minute).to_numpy(np.int32)
        self.dow = (pd.DatetimeIndex(self.giorno.astype("datetime64[D]")).dayofweek).to_numpy(np.int32)

# ---------------------------------------------------------------- indicatori (sul timeframe, serie continua)
def sma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n, min_periods=n).mean().to_numpy()

def ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()

def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    return pd.Series(tr).rolling(n, min_periods=n).mean().to_numpy()

def massimo_prima(x: np.ndarray, n: int) -> np.ndarray:
    """Massimo delle n candele PRIMA (esclusa quella corrente)."""
    return pd.Series(x).shift(1).rolling(n, min_periods=n).max().to_numpy()

def minimo_prima(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).shift(1).rolling(n, min_periods=n).min().to_numpy()

def t_ny(data: np.ndarray | int, minuti_ny: int) -> np.ndarray:
    """Istante UTC (ns) delle ore 'minuti_ny' di New York nel giorno di calendario 'data' (giorni dall'epoca)."""
    d = pd.DatetimeIndex(np.atleast_1d(data).astype("datetime64[D]"))
    loc = (d + pd.Timedelta(minutes=int(minuti_ny))).tz_localize("America/New_York", nonexistent="shift_forward",
                                                                 ambiguous=False)
    return loc.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)

def t_londra(data: np.ndarray | int, minuti_lon: int) -> np.ndarray:
    d = pd.DatetimeIndex(np.atleast_1d(data).astype("datetime64[D]"))
    loc = (d + pd.Timedelta(minutes=int(minuti_lon))).tz_localize("Europe/London", nonexistent="shift_forward",
                                                                  ambiguous=False)
    return loc.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)

def rollover(t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
    """Passaggi delle 23:00 di Roma fra t0 e t1 con il peso dello swap (mercoledì 3, venerdì-domenica 0)."""
    giorni = pd.date_range(pd.Timestamp(t0).normalize() - pd.Timedelta(days=2),
                           pd.Timestamp(t1).normalize() + pd.Timedelta(days=2), freq="D")
    loc = (giorni + pd.Timedelta(hours=23)).tz_localize("Europe/Rome", nonexistent="shift_forward", ambiguous=False)
    peso = np.select([giorni.dayofweek == 2, giorni.dayofweek >= 4], [3.0, 0.0], 1.0)
    t = loc.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)
    return t, peso

def roma(t: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(t).tz_localize("UTC").tz_convert("Europe/Rome").tz_localize(None)



# ========================================================================================== copia da torneo/oro_minuti/motore.py
SPREAD = 0.30                 # $ per oncia per operazione (andata e ritorno)
SWAP_LONG = 0.075             # all'anno, sul prezzo d'entrata, /360 per notte
SWAP_SHORT = 0.01
RISCHIO = 0.01                # 1% del capitale per operazione
LEVA_MAX = 20.0
MAI = np.iinfo(np.int64).max
@dataclass
class Intenzioni:
    """Entrate possibili di una strategia (una riga per entrata). Tutti i tempi in ns UTC."""
    t_att: np.ndarray                    # decisione (mercato) o inizio validità (ordine in attesa)
    lato: np.ndarray                     # +1 long, −1 short, 0 = ordine doppio (long sopra, short sotto)
    tipo: np.ndarray                     # 0 mercato, 1 ordine in attesa (stop)
    t_scad: np.ndarray | None = None     # fine validità degli ordini in attesa
    liv_long: np.ndarray | None = None   # livello dell'ordine long
    liv_short: np.ndarray | None = None  # livello dell'ordine short
    stop_px: np.ndarray | None = None    # stop assoluto (long o unico)
    stop_px2: np.ndarray | None = None   # stop assoluto del lato short di un ordine doppio
    stop_dist: np.ndarray | None = None  # stop come distanza dall'entrata (se stop_px è nan)
    tgt_px: np.ndarray | None = None     # obiettivo assoluto (long o unico)
    tgt_px2: np.ndarray | None = None    # obiettivo assoluto del lato short di un ordine doppio
    tgt_R: np.ndarray | None = None      # obiettivo in multipli di R (usato se tgt_px manca o è troppo vicino)
    tgt_minR: np.ndarray | None = None   # distanza minima (in R) perché tgt_px valga
    t_usc: np.ndarray | None = None      # uscita a tempo (ns) o MAI
    gruppo: np.ndarray | None = None     # per «una al giorno / una per candela»
    atr: np.ndarray | None = None        # ATR al momento della decisione (stop che segue)
    perche: list | None = None           # motivo dell'entrata (long o unico)
    perche2: list | None = None          # motivo del lato short di un ordine doppio

    def __post_init__(self):
        n = len(self.t_att)
        nan = np.full(n, np.nan)

        def _f(x, d):
            return np.asarray(x, dtype=float) if x is not None else d.copy()
        self.t_att = np.asarray(self.t_att, np.int64)
        self.lato = np.asarray(self.lato, np.int64)
        self.tipo = np.asarray(self.tipo, np.int64)
        self.t_scad = np.asarray(self.t_scad, np.int64) if self.t_scad is not None else self.t_att.copy()
        self.liv_long, self.liv_short = _f(self.liv_long, nan), _f(self.liv_short, nan)
        self.stop_px, self.stop_px2, self.stop_dist = _f(self.stop_px, nan), _f(self.stop_px2, nan), _f(self.stop_dist, nan)
        self.tgt_px, self.tgt_px2 = _f(self.tgt_px, nan), _f(self.tgt_px2, nan)
        self.tgt_R, self.tgt_minR = _f(self.tgt_R, nan), _f(self.tgt_minR, nan)
        self.t_usc = np.asarray(self.t_usc, np.int64) if self.t_usc is not None else np.full(n, MAI, np.int64)
        self.gruppo = np.asarray(self.gruppo, np.int64) if self.gruppo is not None else np.full(n, -1, np.int64)
        self.atr = _f(self.atr, nan)
        self.perche = list(self.perche) if self.perche is not None else [""] * n
        self.perche2 = list(self.perche2) if self.perche2 is not None else list(self.perche)

    def __len__(self):
        return len(self.t_att)

@dataclass
class Regole:
    """Uscite e filtri comuni a tutte le entrate di una prova."""
    uscite: dict = field(default_factory=dict)        # lato → tempi (ns) delle candele chiuse che danno l'uscita
    testi: dict = field(default_factory=dict)         # motivo d'uscita → frase semplice per la colonna «perche»
    trail: dict = field(default_factory=dict)         # lato → (tempi da cui vale, livelli) dello stop che segue
    trail_atr: float | None = None                     # stop che segue a k × ATR dal miglior prezzo
    uno_per_gruppo: bool = False
    bp: bool = False                                   # filtri di Biz Pov
    esposizione: bool = False                          # True = esposizione 1× (niente stop, niente rischio fisso)

def prezzo_it(x: float) -> str:
    """Prezzo in stile italiano: 2.034,50."""
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

def vuote() -> Intenzioni:
    z = np.zeros(0)
    return Intenzioni(t_att=z, lato=z, tipo=z)

def unisci(lista: list[Intenzioni]) -> Intenzioni:
    lista = [x for x in lista if len(x)]
    if not lista:
        return vuote()
    campi = ["t_att", "lato", "tipo", "t_scad", "liv_long", "liv_short", "stop_px", "stop_px2", "stop_dist", "tgt_px",
             "tgt_px2", "tgt_R", "tgt_minR", "t_usc", "gruppo", "atr"]
    kw = {c: np.concatenate([getattr(x, c) for x in lista]) for c in campi}
    kw["perche"] = sum((x.perche for x in lista), [])
    kw["perche2"] = sum((x.perche2 for x in lista), [])
    return Intenzioni(**kw)

# ------------------------------------------------------------------------------------------ una operazione
def _primo(m: np.ndarray) -> int:
    k = int(np.argmax(m)) if len(m) else 0
    return k if len(m) and m[k] else -1

def _simula(B: D.Base, i0: int, lato: int, px_in: float, stop0: float, tgt: float, i_last: int, i_sig: int,
            lv_bar: np.ndarray | None, trail_atr: float | None) -> tuple[int, float, str]:
    """Dalla candela d'entrata i0 fino all'uscita. Restituisce (indice, prezzo, motivo)."""
    fine = min(i_last, i_sig - 1, B.n - 1)
    best = px_in
    i = i0
    while i <= fine:
        j = min(fine + 1, i + 4096)
        lo, hi, op = B.l[i:j], B.h[i:j], B.o[i:j]
        st = np.full(j - i, stop0)
        if lv_bar is not None:
            lv = lv_bar[i:j]
            st = np.fmax(st, lv) if lato > 0 else np.fmin(st, lv)
        if trail_atr is not None:
            if lato > 0:
                cm = np.maximum.accumulate(hi)
                prima = np.maximum(best, np.r_[best, cm[:-1]])
                st = np.fmax(st, prima - trail_atr)
                best = max(best, float(cm[-1]))
            else:
                cm = np.minimum.accumulate(lo)
                prima = np.minimum(best, np.r_[best, cm[:-1]])
                st = np.fmin(st, prima + trail_atr)
                best = min(best, float(cm[-1]))
        if lato > 0:
            ks, kt = _primo(lo <= st), _primo(hi >= tgt)
        else:
            ks, kt = _primo(hi >= st), _primo(lo <= tgt)
        if ks >= 0 and (kt < 0 or ks <= kt):
            k = i + ks
            if k > i0:
                px = min(op[ks], st[ks]) if lato > 0 else max(op[ks], st[ks])
            else:
                px = st[ks]
            mosso = np.isfinite(stop0) and abs(st[ks] - stop0) > 1e-9
            return k, float(px), "stop_segue" if mosso else "stop"
        if kt >= 0:
            return i + kt, float(tgt), "obiettivo"
        i = j
    if i_sig <= i_last and i_sig < B.n and fine == i_sig - 1:
        return i_sig, float(B.o[i_sig]), "segnale"
    if fine == i_last and i_last < B.n - 1:
        return i_last, float(B.c[i_last]), "tempo"
    return B.n - 1, float(B.c[B.n - 1]), "fine dati"

def _livelli_per_candela(B: D.Base, trail: tuple) -> np.ndarray:
    t_da, liv = trail
    k = np.searchsorted(t_da, B.t, "right") - 1
    out = np.where(k >= 0, liv[np.clip(k, 0, None)], np.nan)
    return out

def _bp_ok(B: D.Base) -> np.ndarray:
    """Candele della base in cui Biz Pov può entrare: dalle 8:00 di Londra alle 12:00 di New York, non il primo
    venerdì del mese."""
    data = pd.DatetimeIndex(B.giorno.astype("datetime64[D]"))
    primo_ven = (data.dayofweek == 4) & (data.day <= 7)
    return (B.lon_min >= 480) & (B.ny_min < 720) & ~np.asarray(primo_ven) & (B.dow < 5)

def esegui(B: D.Base, I: Intenzioni, R: Regole) -> pd.DataFrame:
    """Esegue le intenzioni in ordine di tempo con una posizione alla volta. Una riga per operazione."""
    if len(I) == 0 or B.n == 0:
        return pd.DataFrame()
    ordine = np.argsort(I.t_att, kind="stable")
    lv_bar = {s: _livelli_per_candela(B, R.trail[s]) for s in R.trail}
    usc = {s: np.asarray(sorted(R.uscite.get(s, [])), np.int64) for s in (1, -1)}
    bp_ok = _bp_ok(B) if R.bp else None
    t_libero = np.iinfo(np.int64).min
    gruppi, giorni_bp, perse_sett = set(), set(), {}
    righe = []
    for k in ordine:
        if I.gruppo[k] >= 0 and R.uno_per_gruppo and I.gruppo[k] in gruppi:
            continue
        if I.tipo[k] == 0:                                   # a mercato
            if I.t_att[k] < t_libero:
                continue
            i0 = int(B.i_da(I.t_att[k]))
            if i0 >= B.n:
                continue
            lato = int(I.lato[k])
            px_in = float(B.o[i0])
            if bp_ok is not None and not bp_ok[i0]:
                continue
        else:                                                # ordine in attesa
            a = int(B.i_da(max(I.t_att[k], t_libero)))
            b = int(B.i_da(I.t_scad[k]))
            if a >= b:
                continue
            hi, lo = B.h[a:b], B.l[a:b]
            ml = hi >= I.liv_long[k] if not np.isnan(I.liv_long[k]) else np.zeros(b - a, bool)
            ms = lo <= I.liv_short[k] if not np.isnan(I.liv_short[k]) else np.zeros(b - a, bool)
            if bp_ok is not None:
                ml &= bp_ok[a:b]
                ms &= bp_ok[a:b]
            kl, ks_ = _primo(ml), _primo(ms)
            if kl < 0 and ks_ < 0:
                continue
            if kl >= 0 and ks_ >= 0 and kl == ks_:           # entrambi nella stessa candela: giorno saltato
                continue
            if kl >= 0 and (ks_ < 0 or kl < ks_):
                i0, lato = a + kl, 1
                px_in = float(max(B.o[i0], I.liv_long[k]))
            else:
                i0, lato = a + ks_, -1
                px_in = float(min(B.o[i0], I.liv_short[k]))
        if R.bp:
            if B.giorno[i0] in giorni_bp or perse_sett.get(int(B.settimana[i0]), 0) >= 5:
                continue
        doppio = I.lato[k] == 0
        stop = I.stop_px2[k] if (doppio and lato < 0) else I.stop_px[k]
        if np.isnan(stop) and not np.isnan(I.stop_dist[k]):
            stop = px_in - lato * I.stop_dist[k]
        dist = abs(px_in - stop) if not np.isnan(stop) else np.nan
        if not R.esposizione:
            if np.isnan(dist) or dist <= 0 or (stop - px_in) * lato >= 0:
                continue
        tgt = I.tgt_px2[k] if (doppio and lato < 0) else I.tgt_px[k]
        if not np.isnan(tgt) and not np.isnan(I.tgt_minR[k]):
            if (tgt - px_in) * lato < I.tgt_minR[k] * dist:
                tgt = np.nan
        if not np.isnan(tgt) and (tgt - px_in) * lato <= 0:
            tgt = np.nan
        if np.isnan(tgt) and not np.isnan(I.tgt_R[k]) and not np.isnan(dist):
            tgt = px_in + lato * I.tgt_R[k] * dist
        t_usc = int(I.t_usc[k])
        venerdi = False
        if R.bp:                                             # niente fine settimana: tutto chiuso venerdì alle 16 NY
            ven = int(B.giorno[i0] + (4 - B.dow[i0]))
            t_ven = int(D.t_ny(ven, 16 * 60)[0])
            venerdi = t_ven < t_usc
            t_usc = min(t_usc, t_ven)
        i_last = int(B.i_da(t_usc)) - 1 if t_usc < MAI else B.n - 1
        if i_last < i0:
            continue
        i_sig = B.n
        if len(usc[lato]):
            p = np.searchsorted(usc[lato], B.t[i0], "right")
            if p < len(usc[lato]):
                i_sig = int(B.i_da(usc[lato][p]))
        trail_atr = R.trail_atr * I.atr[k] if (R.trail_atr and not np.isnan(I.atr[k])) else None
        i1, px_out, motivo = _simula(B, i0, lato, px_in, stop if not np.isnan(stop) else (-np.inf if lato > 0 else np.inf),
                                     tgt, i_last, i_sig, lv_bar.get(lato), trail_atr)
        t_out = int(B.t[i1]) if motivo == "segnale" else int(B.t[i1] + B.passo)
        t_libero = int(B.t[i1]) if motivo == "segnale" else int(B.t[i1] + B.passo)
        if I.gruppo[k] >= 0:
            gruppi.add(int(I.gruppo[k]))
        if motivo == "tempo" and venerdi and i_last == int(B.i_da(t_usc)) - 1:
            testo = "chiusura del venerdì alle 16:00 di New York (filtri di Biz Pov: niente fine settimana)"
        elif motivo == "stop_segue":
            testo = R.testi.get("stop_segue", "stop che segue toccato")
        else:
            testo = R.testi.get(motivo, motivo)
        testo = testo.replace("{minmax}", "minimo" if lato > 0 else "massimo")
        p_in = I.perche2[k] if (doppio and lato < 0) else I.perche[k]
        perche = f"ENTRATA: {p_in}{' (filtri di Biz Pov)' if R.bp else ''}. USCITA: {testo}, a {prezzo_it(px_out)}"
        righe.append((int(i0), int(B.t[i0]), lato, px_in, stop, tgt, dist, int(i1), t_out, px_out, motivo, perche,
                      int(k), int(I.tipo[k])))                     # GARA: intenzione e tipo d'ordine
        if R.bp:
            giorni_bp.add(int(B.giorno[i0]))
            sw = notti_swap(np.array([B.t[i0]]), np.array([t_out]))[0] * (SWAP_LONG if lato > 0 else SWAP_SHORT) / 360 * px_in
            if lato * (px_out - px_in) - SPREAD - sw < 0:
                s = int(B.settimana[i0])
                perse_sett[s] = perse_sett.get(s, 0) + 1
    T = pd.DataFrame(righe, columns=["i_in", "t_in", "lato", "px_in", "stop", "obiettivo", "R_dist", "i_out", "t_out",
                                     "px_out", "uscita", "perche", "k", "tipo"])
    return T

# ------------------------------------------------------------------------------------------ costi e misure
_ROLL: dict = {}

def notti_swap(t_in: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    """Notti di swap (pesate: mercoledì 3) fra entrata e uscita."""
    if len(t_in) == 0:
        return np.zeros(0)
    if "t" not in _ROLL:
        t, p = D.rollover(pd.Timestamp("2011-01-01").value, pd.Timestamp("2027-12-31").value)
        _ROLL["t"], _ROLL["cum"] = t, np.r_[0.0, np.cumsum(p)]
    t, cum = _ROLL["t"], _ROLL["cum"]
    a = np.searchsorted(t, t_in, "right")
    b = np.searchsorted(t, t_out, "right")
    return cum[b] - cum[a]



# ========================================================================================== copia da torneo/oro_minuti/strategie.py
class Mercato:
    def __init__(self, B: D.Base):
        self.B = B
        self._c: dict = {}
        self._cache: dict = {}

    def candele(self, tf: int) -> D.Candele:
        if tf not in self._c:
            self._c[tf] = D.Candele(self.B, tf)
        return self._c[tf]

def _p(x: float) -> str:
    """Prezzo in stile italiano: 2.034,50."""
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

def _ore(m: int) -> str:
    return f"{m // 60}:{m % 60:02d}"

def _riduci(arr: np.ndarray, a: np.ndarray, b: np.ndarray, fn) -> np.ndarray:
    """fn (np.maximum/np.minimum/np.add) su segmenti [a, b) crescenti e non sovrapposti. Segmenti vuoti → nan."""
    if len(a) == 0:
        return np.zeros(0)
    n = len(arr)
    ext = np.r_[arr, arr[-1]]
    idx = np.empty(2 * len(a), np.int64)
    idx[0::2] = np.minimum(a, n)
    idx[1::2] = np.minimum(b, n)
    r = fn.reduceat(ext, idx)[0::2].astype(float)
    r[b <= a] = np.nan
    return r

def _giorni(B: D.Base) -> tuple[np.ndarray, np.ndarray]:
    g, primo = np.unique(B.giorno, return_index=True)
    return g, B.dow[primo]

def _testi(stop: str, obiettivo: str = "obiettivo raggiunto", tempo: str = "uscita all'ora fissata",
           segnale: str = "segnale d'uscita") -> dict:
    return {"stop": stop, "obiettivo": obiettivo, "tempo": tempo, "segnale": segnale,
            "fine dati": "posizione ancora aperta a fine dati, chiusa all'ultimo prezzo"}

# ============================================================================== S01 TTFM
def _cisd(C: D.Candele, lato: int) -> dict:
    """Eventi CISD: una candela non contraria chiude oltre l'apertura della prima candela dell'ultima serie di
    candele contrarie (rosse per comprare, verdi per vendere). swing = estremo dalla prima candela della serie alla
    candela del CISD."""
    o, h, l, c = C.o, C.h, C.l, C.c
    contr = (c < o) if lato > 0 else (c > o)
    d = np.diff(np.r_[0, contr.astype(np.int8), 0])
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1) - 1
    vuoto = {"k": np.zeros(0, np.int64), "s": np.zeros(0, np.int64), "livello": np.zeros(0), "swing": np.zeros(0),
             "swing_i": np.zeros(0, np.int64)}
    if len(s) == 0:
        return vuoto
    n = len(c)
    r_of = np.searchsorted(e, np.arange(n), "left") - 1
    rr = np.clip(r_of, 0, None)
    livello = o[s]
    cond = ~contr & (r_of >= 0) & ((c > livello[rr]) if lato > 0 else (c < livello[rr]))
    ks = np.flatnonzero(cond)
    if len(ks) == 0:
        return vuoto
    uniq, primo = np.unique(r_of[ks], return_index=True)
    k = ks[primo]
    s0 = s[uniq]
    lun = k - s0 + 1
    off = np.arange(lun.sum()) - np.repeat(np.cumsum(lun) - lun, lun)
    idx = np.repeat(s0, lun) + off
    seg = np.repeat(np.arange(len(k)), lun)
    val = l[idx] if lato > 0 else -h[idx]
    ordine = np.lexsort((idx, val, seg))
    pos = np.unique(seg[ordine], return_index=True)[1]
    swing_i = idx[ordine[pos]]
    swing = l[swing_i] if lato > 0 else h[swing_i]
    return {"k": k, "s": s0, "livello": livello[uniq], "swing": swing, "swing_i": swing_i}

def _bias(Bc: D.Candele) -> tuple[np.ndarray, np.ndarray]:
    """bias[b] dalla candela b−1 (ieri) e b−2 (l'altro ieri): +1, −1 o 0; tipo = 'continua' o 'inversione'."""
    n = Bc.n
    bias = np.zeros(n, np.int64)
    tipo = np.array([""] * n, dtype=object)
    if n < 3:
        return bias, tipo
    yh, yl, yc = Bc.h[1:-1], Bc.l[1:-1], Bc.c[1:-1]
    ph, pl = Bc.h[:-2], Bc.l[:-2]
    giu_c = yc < pl
    giu_i = (yh > ph) & (yc < ph)
    su_c = yc > ph
    su_i = (yl < pl) & (yc > pl)
    giu, su = giu_c | giu_i, su_c | su_i
    b = np.where(su & ~giu, 1, np.where(giu & ~su, -1, 0))
    bias[2:] = b
    t = np.where(b == 1, np.where(su_c, "continua", "inversione"), np.where(b == -1, np.where(giu_c, "continua", "inversione"), ""))
    tipo[2:] = t
    return bias, tipo

class _RMQ:
    """Minimo su intervalli brevi (fino a 64 candele) in tempo costante."""

    def __init__(self, x: np.ndarray):
        self.liv = [x.astype(float)]
        k = 1
        while 2 * k <= 64 and 2 * k <= len(x):
            p = self.liv[-1]
            self.liv.append(np.minimum(p[:-k], p[k:]))
            k *= 2

    def min(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """min di x[a..b] (estremi inclusi); a > b → +inf. Intervalli più lunghi della tabella: calcolo diretto."""
        out = np.full(len(a), np.inf)
        ok = b >= a
        lun = (b - a + 1)[ok]
        j = np.floor(np.log2(np.maximum(lun, 1))).astype(int)
        res = np.empty(ok.sum())
        aa, bb = a[ok], b[ok]
        top = len(self.liv) - 1
        for lv in np.unique(j):
            m = j == lv
            if lv <= top:
                arr = self.liv[lv]
                res[m] = np.minimum(arr[aa[m]], arr[bb[m] - (1 << lv) + 1])
            else:
                x = self.liv[0]
                res[m] = [x[p:q + 1].min() for p, q in zip(aa[m], bb[m])]
        out[ok] = res
        return out

def _fvg_ok(S: D.Candele, ev: dict, lato: int, mid: np.ndarray) -> np.ndarray:
    """POI V3: lo swing entra in un FVG del timeframe S nato nelle 20 candele prima della serie, non chiuso prima,
    con la zona nella metà giusta del range di ieri."""
    n_ev = len(ev["k"])
    ok = np.zeros(n_ev, bool)
    if n_ev == 0:
        return ok
    s0 = ev["s"]
    fino = ev["swing_i"] - 1                         # chiusure controllate fino alla candela prima dello swing
    rmq = _RMQ(S.c if lato > 0 else -S.c)
    for d in range(1, 21):
        i = s0 - d
        valid = i >= 2
        ii = np.clip(i, 2, None)
        if lato > 0:                                 # FVG rialzista: zona fra h[i−2] (sotto) e l[i] (sopra)
            fvg = S.l[ii] > S.h[ii - 2]
            sotto, sopra = S.h[ii - 2], S.l[ii]
            chiusa = rmq.min(ii + 1, fino) < sotto   # una chiusura sotto la zona l'ha chiusa
            entra = ev["swing"] <= sopra
            meta = sopra <= mid
        else:                                        # FVG ribassista: zona fra h[i] (sotto) e l[i−2] (sopra)
            fvg = S.h[ii] < S.l[ii - 2]
            sotto, sopra = S.h[ii], S.l[ii - 2]
            chiusa = -rmq.min(ii + 1, fino) > sopra  # una chiusura sopra la zona l'ha chiusa
            entra = ev["swing"] >= sotto
            meta = sotto >= mid
        ok |= valid & fvg & ~chiusa & entra & meta
    return ok

TTFM_ABBINAMENTI = {60: (1440, 60, 60), 5: (1440, 60, 5), 15: (240, 15, 15), 1: (60, 5, 1)}
_NOME_TF = {1: "1 minuto", 3: "3 minuti", 5: "5 minuti", 15: "15 minuti", 60: "1 ora", 240: "4 ore", 1440: "1 giorno"}
def ttfm(M: Mercato, tf: int, var: str):
    b_tf, s_tf, e_tf = TTFM_ABBINAMENTI[tf]
    Bc, S, E = M.candele(b_tf), M.candele(s_tf), M.candele(e_tf)
    bias, tipo_bias = _bias(Bc)
    nome_b = {1440: "ieri", 240: "la candela a 4 ore prima", 60: "l'ora prima"}[b_tf]
    di_b = {1440: "di ieri", 240: "della candela a 4 ore prima", 60: "dell'ora prima"}[b_tf]
    lista = []
    for lato in (1, -1):
        key = ("cisd", s_tf, lato)
        if key not in M._cache:
            M._cache[key] = _cisd(S, lato)
        ev = M._cache[key]
        if len(ev["k"]) == 0:
            continue
        b_sw = np.searchsorted(Bc.start, S.start[ev["swing_i"]], "right") - 1
        b_k = np.searchsorted(Bc.start, S.start[ev["k"]], "right") - 1
        ok = (b_sw == b_k) & (b_sw >= 2)
        b = np.clip(b_sw, 2, None)
        ok &= bias[b] == lato
        y = b - 1
        mid = (Bc.h[y] + Bc.l[y]) / 2
        if var == "V1":
            ok &= (ev["swing"] <= mid) if lato > 0 else (ev["swing"] >= mid)
            poi = ("nella metà bassa del range " if lato > 0 else "nella metà alta del range ") + di_b
        elif var == "V2":
            ok &= (ev["swing"] < Bc.l[y]) if lato > 0 else (ev["swing"] > Bc.h[y])
            poi = ("sotto il minimo " if lato > 0 else "sopra il massimo ") + di_b + " (spazzato)"
        else:
            ok &= _fvg_ok(S, ev, lato, mid)
            poi = "dentro un buco di prezzo (FVG) a " + _NOME_TF[s_tf]
        sel = np.flatnonzero(ok)
        if len(sel) == 0:
            continue
        verso = "rialzista" if lato > 0 else "ribassista"
        if s_tf == e_tf:
            k = ev["k"][sel]
            t_att = S.fine[k]
            stop = ev["swing"][sel]
            bb = b[sel]
            perche = [f"bias {verso} ({_bias_frase(tipo_bias[x], lato, nome_b)}); a {_NOME_TF[s_tf]} CISD sopra "
                      f"{_p(lv)} con lo swing {poi}: {'compro' if lato > 0 else 'vendo'}, stop sul "
                      f"{'minimo' if lato > 0 else 'massimo'} protetto {_p(st)}, obiettivo 2R"
                      if lato > 0 else
                      f"bias {verso} ({_bias_frase(tipo_bias[x], lato, nome_b)}); a {_NOME_TF[s_tf]} CISD sotto "
                      f"{_p(lv)} con lo swing {poi}: vendo, stop sul massimo protetto {_p(st)}, obiettivo 2R"
                      for x, lv, st in zip(bb, ev["livello"][sel], stop)]
            lista.append(Intenzioni(t_att=t_att, lato=np.full(len(sel), lato), tipo=np.zeros(len(sel)), stop_px=stop,
                                    tgt_R=np.full(len(sel), 2.0), t_usc=Bc.fine[bb], gruppo=bb, perche=perche))
        else:
            keyE = ("cisd", e_tf, lato)
            if keyE not in M._cache:
                M._cache[keyE] = _cisd(E, lato)
            evE = M._cache[keyE]
            if len(evE["k"]) == 0:
                continue
            t_serie = E.start[evE["s"]]
            t_cisd = E.fine[evE["k"]]
            t_list, st_list, b_list, pq = [], [], [], []
            for j in sel:
                t_arm = S.fine[ev["k"][j]]
                bj = int(b[j])
                t_fine = Bc.fine[bj]
                q = np.searchsorted(t_serie, t_arm, "left")
                if q >= len(t_serie) or t_cisd[q] > t_fine - E.tf_min * MIN:
                    continue
                a0 = np.searchsorted(E.start, t_arm, "left")
                a1 = np.searchsorted(E.start, t_cisd[q], "left")      # candele E fino a quella del CISD esclusa
                swS = ev["swing"][j]
                cc = E.c[a0:a1]
                if len(cc) and ((cc < swS).any() if lato > 0 else (cc > swS).any()):
                    continue                                          # armamento annullato prima dell'entrata
                t_list.append(t_cisd[q])
                st_list.append(evE["swing"][q])
                b_list.append(bj)
                pq.append(f"bias {verso} ({_bias_frase(tipo_bias[bj], lato, nome_b)}); a {_NOME_TF[s_tf]} CISD "
                          f"{'sopra' if lato > 0 else 'sotto'} {_p(ev['livello'][j])} con lo swing {poi}; a "
                          f"{_NOME_TF[e_tf]} CISD {'sopra' if lato > 0 else 'sotto'} {_p(evE['livello'][q])}: "
                          f"{'compro' if lato > 0 else 'vendo'}, stop sul {'minimo' if lato > 0 else 'massimo'} "
                          f"protetto {_p(evE['swing'][q])}, obiettivo 2R")
            if t_list:
                n = len(t_list)
                bl = np.asarray(b_list)
                lista.append(Intenzioni(t_att=np.asarray(t_list), lato=np.full(n, lato), tipo=np.zeros(n),
                                        stop_px=np.asarray(st_list), tgt_R=np.full(n, 2.0), t_usc=Bc.fine[bl],
                                        gruppo=bl, perche=pq))
    R = Regole(uno_per_gruppo=True, testi=_testi("stop sul {minmax} protetto", "obiettivo 2R raggiunto",
                                                    f"fine della candela del bias ({_NOME_TF[b_tf]}) senza stop né obiettivo"))
    return unisci(lista), R

def _bias_frase(tipo: str, lato: int, nome_b: str) -> str:
    if lato > 0:
        return (f"{nome_b} ha chiuso sopra il massimo della candela prima" if tipo == "continua"
                else f"{nome_b} ha spazzato il minimo della candela prima e ha richiuso sopra")
    return (f"{nome_b} ha chiuso sotto il minimo della candela prima" if tipo == "continua"
            else f"{nome_b} ha spazzato il massimo della candela prima e ha richiuso sotto")

# ============================================================================== S02 volume profile
def _profili(B: D.Base, chiave: np.ndarray) -> pd.DataFrame:
    """Profilo del volume (128 righe, area di valore 70%) per ogni valore di 'chiave' (giorno o settimana)."""
    u, primo = np.unique(chiave, return_index=True)
    ultimo = np.r_[primo[1:], B.n]
    lo = np.minimum.reduceat(B.l, primo)
    hi = np.maximum.reduceat(B.h, primo)
    g = np.repeat(np.arange(len(u)), ultimo - primo)
    rh = (hi - lo) / 128.0
    ok_g = rh > 0
    rhg = np.where(ok_g, rh, 1.0)[g]
    a = np.clip(np.floor((B.l - lo[g]) / rhg), 0, 127).astype(np.int64)
    b = np.clip(np.floor((B.h - lo[g]) / rhg), 0, 127).astype(np.int64)
    quota = B.v / (b - a + 1)
    diff = np.zeros((len(u), 129))
    np.add.at(diff, (g, a), quota)
    np.add.at(diff, (g, b + 1), -quota)
    vol = np.cumsum(diff, axis=1)[:, :128]
    poc_r = vol.argmax(axis=1)
    val, vah = np.full(len(u), np.nan), np.full(len(u), np.nan)
    for i in range(len(u)):
        if not ok_g[i]:
            continue
        v = vol[i]
        tot = v.sum()
        if tot <= 0:
            continue
        sotto = sopra = poc_r[i]
        acc = v[poc_r[i]]
        while acc < 0.7 * tot and (sotto > 0 or sopra < 127):
            vs = v[sopra + 1] if sopra < 127 else -1.0
            vb = v[sotto - 1] if sotto > 0 else -1.0
            if vs >= vb:
                sopra += 1
                acc += vs
            else:
                sotto -= 1
                acc += vb
        val[i] = lo[i] + sotto * rh[i]
        vah[i] = lo[i] + (sopra + 1) * rh[i]
    poc = np.where(ok_g & (vol.sum(axis=1) > 0), lo + (poc_r + 0.5) * rh, np.nan)
    return pd.DataFrame({"chiave": u, "poc": poc, "val": val, "vah": vah, "lo": lo, "hi": hi,
                         "apertura": B.o[primo]}).set_index("chiave")

def volume_profile(M: Mercato, tf: int, var: str):
    B = M.B
    if "prof_g" not in M._cache:
        M._cache["prof_g"] = _profili(B, B.giorno)
        M._cache["prof_s"] = _profili(B, B.settimana)
    PG, PS = M._cache["prof_g"], M._cache["prof_s"]
    C = M.candele(tf)
    giorni = PG.index.to_numpy()
    pos = np.searchsorted(giorni, C.giorno)
    ieri_ok = pos >= 1
    ip = np.clip(pos - 1, 0, None)
    poc = np.where(ieri_ok, PG["poc"].to_numpy()[ip], np.nan)
    lo_ieri = np.where(ieri_ok, PG["lo"].to_numpy()[ip], np.nan)
    sett = C.giorno - C.dow
    sett_u = PS.index.to_numpy()
    ps = np.searchsorted(sett_u, sett)
    apertura_dom = PS["apertura"].to_numpy()[np.clip(ps, 0, len(sett_u) - 1)]
    val_sett = np.where(ps >= 1, PS["val"].to_numpy()[np.clip(ps - 1, 0, None)], np.nan)
    fine_giorno = D.t_ny(C.giorno, 17 * 60)
    o, h, l, c = C.o, C.h, C.l, C.c
    l_prima = np.r_[np.nan, l[:-1]]
    corto = (o >= poc) & (c < poc)
    lungo = (l <= poc) & (c > poc) & (l < l_prima)
    if var == "V3":
        lungo &= (c > apertura_dom) & (c > val_sett)
    lista = []
    for lato, m in ((1, lungo), (-1, corto)):
        j = np.flatnonzero(m & (C.fine < fine_giorno))
        if len(j) == 0:
            continue
        n = len(j)
        if lato > 0:
            stop = l[j]
            tgt = apertura_dom[j] if var == "V1" else np.full(n, np.nan)
            perche = [f"candela a {_NOME_TF[tf]} spazza il minimo della candela prima, tocca il POC di ieri "
                      f"({_p(pp)}) e chiude sopra: compro, stop sotto il minimo della candela {_p(s)}, "
                      + (f"obiettivo l'apertura della domenica {_p(t)} (o 2R se troppo vicina)" if var == "V1" else "obiettivo 2R")
                      + (" (filtro: sopra l'apertura della domenica e il VAL della settimana scorsa)" if var == "V3" else "")
                      for pp, s, t in zip(poc[j], stop, apertura_dom[j])]
        else:
            stop = h[j]
            tgt = lo_ieri[j] if var == "V1" else np.full(n, np.nan)
            perche = [f"candela a {_NOME_TF[tf]} apre sopra il POC di ieri ({_p(pp)}) e chiude sotto: vendo, stop "
                      f"sopra il massimo della candela {_p(s)}, "
                      + (f"obiettivo il minimo di ieri {_p(t)} (o 2R se troppo vicino)" if var == "V1" else "obiettivo 2R")
                      for pp, s, t in zip(poc[j], stop, lo_ieri[j])]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_px=stop, tgt_px=tgt,
                                tgt_minR=np.full(n, 1.0) if var == "V1" else None, tgt_R=np.full(n, 2.0),
                                t_usc=fine_giorno[j], gruppo=C.giorno[j], perche=perche))
    R = Regole(uno_per_gruppo=True, testi=_testi("stop oltre l'estremo della candela del segnale", "obiettivo raggiunto",
                                                    "fine del giorno di borsa (17:00 di New York)"))
    return unisci(lista), R

# ============================================================================== S07 struttura
def _swing(h: np.ndarray, l: np.ndarray, k: int):
    """Massimi e minimi di swing (frattale k per lato): indici, valori e indice di conferma (i + k)."""
    n = len(h)
    sh = pd.Series(h)
    sl = pd.Series(l)
    sx_h = sh.shift(1).rolling(k, min_periods=k).max().to_numpy()
    dx_h = sh[::-1].shift(1).rolling(k, min_periods=k).max().to_numpy()[::-1]
    sx_l = sl.shift(1).rolling(k, min_periods=k).min().to_numpy()
    dx_l = sl[::-1].shift(1).rolling(k, min_periods=k).min().to_numpy()[::-1]
    i_h = np.flatnonzero((h > sx_h) & (h >= dx_h))
    i_l = np.flatnonzero((l < sx_l) & (l <= dx_l))
    return i_h, h[i_h], i_h + k, i_l, l[i_l], i_l + k

def _ultimi(conf: np.ndarray, val: np.ndarray, n: int):
    """Per ogni candela t: valore dell'ultimo e del penultimo swing confermati entro t."""
    cnt = np.searchsorted(conf, np.arange(n), "right")
    ult = np.where(cnt >= 1, val[np.clip(cnt - 1, 0, None)] if len(val) else np.nan, np.nan)
    pen = np.where(cnt >= 2, val[np.clip(cnt - 2, 0, None)] if len(val) else np.nan, np.nan)
    return ult, pen

def struttura(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    k = 3 if var == "V3" else 2
    i_h, v_h, c_h, i_l, v_l, c_l = _swing(C.h, C.l, k)
    sh_u, sh_p = _ultimi(c_h, v_h, C.n)
    sl_u, sl_p = _ultimi(c_l, v_l, C.n)
    c = C.c
    c_prima = np.r_[np.nan, c[:-1]]
    su = (sh_u > sh_p) & (sl_u > sl_p)
    giu = (sh_u < sh_p) & (sl_u < sl_p)
    lungo = su & (c > sh_u) & (c_prima <= sh_u)
    corto = giu & (c < sl_u) & (c_prima >= sl_u)
    lista = []
    for lato, m in ((1, lungo), (-1, corto)):
        j = np.flatnonzero(m)
        if len(j) == 0:
            continue
        n = len(j)
        stop = sl_u[j] if lato > 0 else sh_u[j]
        lv = sh_u[j] if lato > 0 else sl_u[j]
        perche = [f"a {_NOME_TF[tf]} massimi e minimi {'crescenti' if lato > 0 else 'decrescenti'} e chiusura "
                  f"{'sopra l' if lato > 0 else 'sotto l'}'ultimo {'massimo' if lato > 0 else 'minimo'} di swing {_p(x)}: "
                  f"{'compro' if lato > 0 else 'vendo'}, stop sull'ultimo {'minimo' if lato > 0 else 'massimo'} di swing {_p(s)}, "
                  + ("fuori quando la struttura si rompe" if var == "V2" else "obiettivo 2R")
                  for x, s in zip(lv, stop)]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_px=stop,
                                tgt_R=None if var == "V2" else np.full(n, 2.0), perche=perche))
    R = Regole(testi=_testi("stop sull'ultimo swing contrario", "obiettivo 2R raggiunto"))
    if var == "V2":
        R.uscite = {1: C.fine[c < sl_u], -1: C.fine[c > sh_u]}
        R.testi["segnale"] = "la struttura si rompe (chiusura oltre l'ultimo swing contrario)"
    return unisci(lista), R

# ============================================================================== S08 Donchian
def donchian(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    h, l, c = C.h, C.l, C.c
    hh, ll = D.massimo_prima(h, 20), D.minimo_prima(l, 20)
    e200 = D.ema(c, 200)
    a14 = D.atr(h, l, c, 14)
    lungo = (c > hh) & (c > e200) & ~np.isnan(a14)
    corto = (c < ll) & (c < e200) & ~np.isnan(a14)
    lista = []
    for lato, m in ((1, lungo), (-1, corto)):
        j = np.flatnonzero(m)
        if len(j) == 0:
            continue
        n = len(j)
        perche = [f"a {_NOME_TF[tf]} chiusura {'sopra il massimo' if lato > 0 else 'sotto il minimo'} delle 20 candele "
                  f"({_p(x)}) e {'sopra' if lato > 0 else 'sotto'} la EMA 200 ({_p(e)}): {'compro' if lato > 0 else 'vendo'}, "
                  f"stop a 1,5 ATR ({_p(1.5 * a)} $), " + ("obiettivo 2R" if var == "V2" else "fuori sul lato opposto del canale")
                  for x, e, a in zip((hh if lato > 0 else ll)[j], e200[j], a14[j])]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_dist=1.5 * a14[j],
                                tgt_R=np.full(n, 2.0) if var == "V2" else None, perche=perche))
    R = Regole(testi=_testi("stop a 1,5 ATR toccato", "obiettivo 2R raggiunto"))
    if var == "V1":
        R.uscite = {1: C.fine[c < ll], -1: C.fine[c > hh]}
        R.testi["segnale"] = "chiusura oltre il lato opposto del canale di 20 candele"
    return unisci(lista), R

# ============================================================================== S09 candele ATR
def candele_atr(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    h, l, c = C.h, C.l, C.c
    kk = 1.0 if var == "V1" else 1.5
    a_prima = np.r_[np.nan, D.atr(h, l, c, 14)[:-1]]
    c_prima = np.r_[np.nan, c[:-1]]
    ven = C.giorno + (4 - C.dow)
    t_ven16 = D.t_ny(ven, 16 * 60)
    t_ven12 = D.t_ny(ven, 12 * 60)
    ok = (C.fine <= t_ven12) & ~np.isnan(a_prima) & (C.dow < 5)
    lungo = ok & (c - c_prima > kk * a_prima)
    corto = ok & (c_prima - c > kk * a_prima)
    lista = []
    for lato, m in ((1, lungo), (-1, corto)):
        j = np.flatnonzero(m)
        if len(j) == 0:
            continue
        n = len(j)
        dopo20 = np.where(j + 20 < C.n, C.fine[np.minimum(j + 20, C.n - 1)], MAI)
        t_usc = np.minimum(dopo20, t_ven16[j])
        perche = [f"a {_NOME_TF[tf]} la candela chiude {'sopra' if lato > 0 else 'sotto'} la chiusura prima di "
                  f"{_p(abs(d))} $ (più di {str(kk).replace(".", ",")} ATR = {_p(kk * a)} $): {'compro' if lato > 0 else 'vendo'}, stop a 1 ATR, "
                  f"obiettivo 2R, fuori dopo 20 candele o il venerdì alle 16"
                  for d, a in zip((c - c_prima)[j], a_prima[j])]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_dist=a_prima[j],
                                tgt_R=np.full(n, 2.0), t_usc=t_usc, perche=perche))
    R = Regole(testi=_testi("stop a 1 ATR toccato", "obiettivo 2R raggiunto", "20 candele passate o venerdì alle 16:00 di New York"))
    return unisci(lista), R

# ============================================================================== S10 Tartarughe
def tartarughe(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    h, l, c = C.h, C.l, C.c
    hh20, ll20 = D.massimo_prima(h, 20), D.minimo_prima(l, 20)
    ll10, hh10 = D.minimo_prima(l, 10), D.massimo_prima(h, 10)
    a20 = np.r_[np.nan, D.atr(h, l, c, 20)[:-1]]
    # ordine in attesa per ogni candela del timeframe: sul massimo delle 20 (V1) o su entrambi i lati (V2)
    j = np.flatnonzero(~np.isnan(a20) & ~np.isnan(hh20) & ~np.isnan(ll20))
    if len(j) == 0:
        return vuote(), Regole()
    n = len(j)
    nome = _NOME_TF[tf]
    p_long = [f"a {nome} il prezzo supera il massimo delle 20 candele ({_p(x)}): compro, stop a 2 ATR ({_p(2 * a)} $) e "
              f"stop che segue sul minimo delle 10 candele" for x, a in zip(hh20[j], a20[j])]
    p_short = [f"a {nome} il prezzo scende sotto il minimo delle 20 candele ({_p(x)}): vendo, stop a 2 ATR ({_p(2 * a)} $) "
               f"e stop che segue sul massimo delle 10 candele" for x, a in zip(ll20[j], a20[j])]
    I = Intenzioni(t_att=C.start[j], t_scad=C.fine[j], lato=np.zeros(n) if var == "V2" else np.ones(n), tipo=np.ones(n),
                   liv_long=hh20[j], liv_short=ll20[j] if var == "V2" else None, stop_dist=2 * a20[j],
                   perche=p_long, perche2=p_short)
    R = Regole(trail={1: (C.start, ll10), -1: (C.start, hh10)},
               testi=_testi("stop fisso a 2 ATR toccato"))
    R.testi["stop_segue"] = "stop che segue toccato (minimo o massimo delle 10 candele)"
    return I, R

# ============================================================================== S11 EMA 9/21 + 200
def ema_incrocio(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    h, l, c = C.h, C.l, C.c
    e9, e21, e200 = D.ema(c, 9), D.ema(c, 21), D.ema(c, 200)
    a14 = D.atr(h, l, c, 14)
    su = (e9 > e21) & (np.r_[np.nan, e9[:-1]] <= np.r_[np.nan, e21[:-1]])
    giu = (e9 < e21) & (np.r_[np.nan, e9[:-1]] >= np.r_[np.nan, e21[:-1]])
    lista = []
    for lato, m in ((1, su & (c > e200)), (-1, giu & (c < e200))):
        j = np.flatnonzero(m & ~np.isnan(a14))
        if len(j) == 0:
            continue
        n = len(j)
        perche = [f"a {_NOME_TF[tf]} la EMA 9 incrocia {'sopra' if lato > 0 else 'sotto'} la EMA 21 con il prezzo "
                  f"{'sopra' if lato > 0 else 'sotto'} la EMA 200 ({_p(e)}): {'compro' if lato > 0 else 'vendo'}, stop a 1,5 ATR, "
                  + ("obiettivo 2R" if var == "V2" else "fuori all'incrocio opposto") for e in e200[j]]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_dist=1.5 * a14[j],
                                tgt_R=np.full(n, 2.0) if var == "V2" else None, perche=perche))
    R = Regole(testi=_testi("stop a 1,5 ATR toccato", "obiettivo 2R raggiunto"))
    if var == "V1":
        R.uscite = {1: C.fine[giu], -1: C.fine[su]}
        R.testi["segnale"] = "incrocio opposto delle EMA 9 e 21"
    return unisci(lista), R

# ============================================================================== S13 salto del lunedì
def salto_lunedi(M: Mercato, tf: int, var: str):
    B, C = M.B, M.candele(tf)
    kk = 0.5 if var == "V1" else 1.0
    G = M.candele(1440)
    a14g = D.atr(G.h, G.l, G.c, 14)
    sett = C.giorno - C.dow
    primo = np.r_[True, sett[1:] != sett[:-1]]
    j0 = np.flatnonzero(primo)[1:]                      # prima candela di ogni settimana (dalla seconda settimana)
    lista_t, lato_l, st_l, tg_l, usc_l, g_l, pq = [], [], [], [], [], [], []
    for j in j0:
        ven_c = C.c[j - 1]                                # ultima chiusura prima della riapertura
        apertura = C.o[j]
        gd = np.searchsorted(G.start, C.start[j], "right") - 1   # candela giornaliera in corso (lunedì)
        if gd < 1 or np.isnan(a14g[gd - 1]):
            continue
        a = a14g[gd - 1]
        salto = apertura - ven_c
        if salto <= -kk * a and C.c[j] < ven_c:
            lato = 1
        elif salto >= kk * a and C.c[j] > ven_c:
            lato = -1
        else:
            continue
        lista_t.append(C.fine[j])
        lato_l.append(lato)
        st_l.append(a)
        tg_l.append(ven_c)
        usc_l.append(int(B.inizio_giorno[C.prima[j]] + D.GIORNO))
        g_l.append(int(C.giorno[j]))
        pq.append(f"la settimana riapre con un salto {'in giù' if lato > 0 else 'in su'} di {_p(abs(salto))} $ "
                  f"(oltre {str(kk).replace(".", ",")} ATR giornaliero = {_p(kk * a)} $) e dopo la prima candela a {_NOME_TF[tf]} il salto è ancora "
                  f"aperto: {'compro' if lato > 0 else 'vendo'} per la chiusura del salto, obiettivo la chiusura del venerdì "
                  f"{_p(ven_c)}, stop a 1 ATR")
    if not lista_t:
        return vuote(), Regole()
    n = len(lista_t)
    I = Intenzioni(t_att=np.asarray(lista_t), lato=np.asarray(lato_l), tipo=np.zeros(n), stop_dist=np.asarray(st_l),
                   tgt_px=np.asarray(tg_l), t_usc=np.asarray(usc_l), gruppo=np.asarray(g_l), perche=pq)
    R = Regole(uno_per_gruppo=True, testi=_testi("stop a 1 ATR giornaliero toccato", "salto richiuso (chiusura del venerdì raggiunta)",
                                                    "fine del lunedì (17:00 di New York)"))
    return I, R

# ============================================================================== S14 fascia asiatica
def fascia_asiatica(M: Mercato, tf: int, var: str):
    B, C = M.B, M.candele(tf)
    giorni, dow = _giorni(B)
    giorni = giorni[dow < 5]
    T0, T1 = D.t_londra(giorni, 2 * 60), D.t_londra(giorni, 8 * 60)
    T2, T3 = D.t_londra(giorni, 12 * 60), D.t_londra(giorni, 16 * 60)
    a, b = B.i_da(T0), B.i_da(T1)
    minimo_barre = max(1, (360 // B.passo_min) // 2)
    pieni = (b - a) >= minimo_barre
    hi = _riduci(B.h, a, b, np.maximum)
    lo = _riduci(B.l, a, b, np.minimum)
    g_idx = pd.Series(np.arange(len(giorni)), index=giorni)
    gi = g_idx.reindex(C.giorno).to_numpy()
    ok = ~np.isnan(gi)
    gi = np.nan_to_num(gi, nan=0).astype(np.int64)
    ok &= pieni[gi] & (C.start >= T1[gi]) & (C.fine <= T2[gi]) & (hi[gi] > lo[gi])
    c = C.c
    lista = []
    for lato in (1, -1):
        m = ok & ((c > hi[gi]) if lato > 0 else (c < lo[gi]))
        j = np.flatnonzero(m)
        if len(j) == 0:
            continue
        n = len(j)
        g = gi[j]
        mid = (hi[g] + lo[g]) / 2
        if var == "V1":
            stop = lo[g] if lato > 0 else hi[g]
            tgR = 1.0
        else:
            stop = mid
            tgR = 2.0
        perche = [f"fascia asiatica 2:00-8:00 di Londra fra {_p(y)} e {_p(x)}: la candela a {_NOME_TF[tf]} chiude "
                  f"{'sopra' if lato > 0 else 'sotto'}: {'compro' if lato > 0 else 'vendo'}, stop "
                  + ("all'altro lato della fascia" if var == "V1" else "a metà fascia") + f" {_p(s)}, obiettivo {tgR:.0f}R"
                  for x, y, s in zip(hi[g], lo[g], stop)]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_px=stop,
                                tgt_R=np.full(n, tgR), t_usc=T3[g], gruppo=giorni[g], perche=perche))
    I = unisci(lista)
    if len(I):                                       # conta solo la prima candela del giorno che chiude fuori
        ordine = np.lexsort((I.t_att, I.gruppo))
        primo = ordine[np.r_[True, I.gruppo[ordine][1:] != I.gruppo[ordine][:-1]]]
        I = _sotto(I, np.sort(primo))
    R = Regole(uno_per_gruppo=True, testi=_testi("stop toccato", "obiettivo raggiunto", "chiusura delle 16:00 di Londra"))
    return I, R

def _sotto(I: Intenzioni, idx: np.ndarray) -> Intenzioni:
    campi = ["t_att", "lato", "tipo", "t_scad", "liv_long", "liv_short", "stop_px", "stop_px2", "stop_dist", "tgt_px",
             "tgt_px2", "tgt_R", "tgt_minR", "t_usc", "gruppo", "atr"]
    kw = {c: getattr(I, c)[idx] for c in campi}
    kw["perche"] = [I.perche[i] for i in idx]
    kw["perche2"] = [I.perche2[i] for i in idx]
    return Intenzioni(**kw)

# ============================================================================== strategie a esposizione 1×
def _periodi_spezzati(C: D.Candele, pos: np.ndarray, testo_in: list, testo_out: str):
    """Da una posizione 0/1 decisa alla chiusura di ogni candela alle entrate (quando si accende) e alle uscite."""
    pos = pos.astype(bool)
    prima = np.r_[False, pos[:-1]]
    j = np.flatnonzero(pos & ~prima)
    I = Intenzioni(t_att=C.fine[j], lato=np.ones(len(j)), tipo=np.zeros(len(j)), perche=[testo_in[x] for x in j])
    R = Regole(esposizione=True, uscite={1: C.fine[~pos]},
               testi=_testi("", "", "fine del periodo di prova", testo_out))
    return I, R

def fattori_oro(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    serie = D.fred("usa_tasso_reale_10a.csv" if var == "V1" else "dollaro_indice_ampio.csv")
    media = serie.rolling(100, min_periods=100).mean()
    sotto = (serie < media).astype(float)
    sotto[media.isna()] = np.nan
    giorno_c = pd.DatetimeIndex(C.giorno.astype("datetime64[D]"))
    # dato del giorno prima: valore FRED con data < giorno della candela
    s = sotto.reindex(sotto.index.union(giorno_c)).ffill().shift(1).reindex(giorno_c).to_numpy()
    pos = np.nan_to_num(s, nan=0.0) > 0.5
    nome = "il tasso reale USA a 10 anni" if var == "V1" else "l'indice del dollaro"
    testi = [f"{nome} è sotto la sua media di 100 giorni: tengo l'oro (esposizione 1×)"] * C.n
    return _periodi_spezzati(C, pos, testi, f"{nome} torna sopra la media di 100 giorni")

def media_200(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    s200 = D.sma(C.c, 200)
    pos = C.c > s200
    testi = [f"chiusura {_p(x)} sopra la media di 200 giorni ({_p(m)}): tengo l'oro" for x, m in zip(C.c, s200)]
    return _periodi_spezzati(C, pos, testi, "chiusura sotto la media di 200 giorni")

def notte_asiatica(M: Mercato, tf: int, var: str):
    B = M.B
    giorni, dow = _giorni(B)
    giorni = giorni[dow < 5]
    inizio = D.t_ny(giorni - 1, 18 * 60)
    fine = D.t_ny(giorni, 2 * 60)
    n = len(giorni)
    I = Intenzioni(t_att=inizio, lato=np.ones(n), tipo=np.zeros(n), t_usc=fine, gruppo=giorni,
                   perche=["riapertura delle 18:00 di New York: compro per la notte asiatica"] * n)
    return I, Regole(esposizione=True, uno_per_gruppo=True, testi=_testi("", "", "uscita delle 2:00 di New York"))

VARIANTI = {
    "ttfm": {"V1": "swing nella metà giusta del range di ieri", "V2": "swing oltre l'estremo di ieri (spazzato)",
             "V3": "swing dentro un buco di prezzo (FVG) non chiuso"},
    "volume_profile": {"V1": "obiettivi del video (minimo di ieri / apertura della domenica, se ≥ 1R, altrimenti 2R)",
                       "V2": "obiettivo 2R", "V3": "2R e long solo sopra l'apertura della domenica e il VAL della settimana scorsa"},
    "orb_new_york": {"V1": "obiettivo 10R (lo studio)", "V2": "obiettivo 2R",
                     "V3": "ordini sui due lati dell'intervallo fino alle 12:00, niente obiettivo"},
    "orb_comex": {"V1": "obiettivo 10R", "V2": "obiettivo 2R", "V3": "ordini sui due lati fino alle 12:00, niente obiettivo"},
    "ict_finestre": {"V1": "obiettivo l'altro lato della finestra (se ≥ 1R, altrimenti 2R)", "V2": "obiettivo 2R"},
    "banda_rumore": {"V1": "sessione di New York, stop 2 ATR", "V2": "New York con stop che segue a 3,5 ATR",
                     "V3": "sessione da Londra (8:00), stop 2 ATR"},
    "struttura": {"V1": "frattale 2, obiettivo 2R", "V2": "frattale 2, fuori quando la struttura si rompe",
                  "V3": "frattale 3, obiettivo 2R"},
    "donchian": {"V1": "fuori sul lato opposto del canale", "V2": "obiettivo 2R"},
    "candele_atr": {"V1": "soglia 1,0 ATR", "V2": "soglia 1,5 ATR"},
    "tartarughe": {"V1": "solo long", "V2": "long e short"},
    "ema_incrocio": {"V1": "fuori all'incrocio opposto", "V2": "obiettivo 2R"},
    "vwap_ema9": {"V1": "fuori all'incrocio opposto, stop 1,5 ATR", "V2": "stop 1 ATR, obiettivo 2R"},
    "salto_lunedi": {"V1": "salto oltre 0,5 ATR", "V2": "salto oltre 1 ATR"},
    "fascia_asiatica": {"V1": "stop all'altro lato, obiettivo 1R", "V2": "stop a metà fascia, obiettivo 2R"},
    "fattori_oro": {"V1": "tasso reale USA a 10 anni sotto la media 100", "V2": "dollaro sotto la media 100"},
    "oro_tenuto": {"V1": "sempre comprato"}, "media_200": {"V1": "sopra la media 200"},
    "notte_asiatica": {"V1": "dalle 18:00 alle 2:00 di New York"},
}


# ==================================================================== ADATTAMENTO ALLA GARA
# Scritto a mano per la gara il 15/12/2026 (sopra c'è solo la copia congelata). Decisioni, con i numeri delle prove, in
# ricerca/oro_in_gara_2026-12-15/PIANO_INTEGRAZIONE.md. In breve:
#  1. Mercato ORO_EUR della gara: PAXG/EUR di Kraken dal vivo; nello storico XAU/EUR di Dukascopy sul calendario di
#     24 ore su 24 (ore senza oro = candele piatte), come la gara fa già per i giorni.
#  2. Orari: fusi veri con l'ora legale (New York, Londra), come nella copia. Le regole guardano solo le candele con
#     l'oro vero aperto: da domenica 18:00 a venerdì 17:00 di New York, senza la pausa delle 17-18, chiuso il 25/12,
#     l'1/1 e il Venerdì Santo. Il giornaliero (1g) usa i giorni UTC da lunedì a venerdì. Quando l'oro è chiuso PAXG
#     si muove lo stesso: la posizione resta com'è, niente decisioni e niente stop controllati.
#  3. La gara decide alla chiusura di una candela ed esegue all'apertura della dopo. Ordine a mercato dell'originale
#     (all'apertura della candela i) = peso cambiato sulla candela prima di i: stessa ora d'esecuzione (anche la
#     riapertura della domenica per un segnale del venerdì). Stop, obiettivo, ordine in attesa o uscita a tempo
#     dentro la candela i = peso cambiato alla chiusura di i, eseguito all'apertura dopo (la gara non ha ordini a un
#     livello). Uscita su segnale = come un ordine a mercato.
#  4. Candela fantasma: dal vivo la candela dopo l'ultima chiusa non c'è ancora e il motore dell'originale non
#     registrerebbe un'entrata decisa adesso. Si aggiunge una candela piatta all'ora della prossima apertura dell'oro:
#     le decisioni sull'ultima candela chiusa diventano subito pesi (se si eseguono alla candela dopo) e le regole a
#     calendario (notte asiatica) vedono il giorno nuovo. I segnali calcolati sulla fantasma cadono sempre dopo la
#     fine dei dati e non contano: i pesi del passato non cambiano quando arrivano candele nuove.
#  5. 4 ore con confini UTC 00/04/08/12/16/20. Le candele giornaliere ricavate dall'orario (bias del TTFM, ATR del
#     salto del lunedì) restano giorni di borsa dalle 17:00 alle 17:00 di New York, come nell'originale.
#  6. Dimensione: niente leva, al massimo 1x il conto. Le regole con lo stop rischiano l'1% come l'originale ma con il
#     tetto di 1x invece di 20x: peso = min(1, 1% x prezzo / distanza dello stop), con il prezzo della decisione.
#     Notte asiatica, media 200 e fattori dell'oro (esposizione 1x nell'originale) pesano 1.
#  7. Short dove la regola li prevede (peso negativo, CFD come v_oro_rotture). Filtri di Biz Pov quelli della copia.

PARTENZA = "2026-12-15"
MERCATO = "ORO_EUR"
TASSO = "TASSO_REALE_USA"              # mercato di solo segnale (peso sempre 0) per fattori_oro
_NOME_SERIE = "usa_tasso_reale_10a.csv"
_SERIE: dict = {}
LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TF_MIN = {"1h": 60, "4h": 240, "1g": 1440}
_TF_PAROLE = {"1h": "1 ora", "4h": "4 ore", "1g": "1 giorno"}


def fred(nome: str) -> pd.Series:
    """GARA: al posto di dati.fred, che leggeva un file. La serie la mette calcola() dai dati della gara."""
    if nome not in _SERIE:
        raise KeyError(f"serie {nome} assente: in gara arriva dal mercato di solo segnale {TASSO}")
    return _SERIE[nome]


# ---------------------------------------------------------------- calendario dell'oro vero
def _venerdi_santi(anni) -> list:
    out = []
    for a in anni:                      # Pasqua gregoriana (algoritmo di Meeus/Jones/Butcher), meno due giorni
        g, s, c = a % 19, a // 100, a % 100
        h = (19 * g + s - s // 4 - (s - (s + 8) // 25 + 1) // 3 + 15) % 30
        ll = (32 + 2 * (s % 4) + 2 * (c // 4) - h - c % 4) % 7
        m = (g + 11 * h + 22 * ll) // 451
        mese, giorno = divmod(h + ll - 7 * m + 114, 31)
        out.append(pd.Timestamp(a, mese, giorno + 1) - pd.Timedelta(days=2))
    return out


def _festa(g: pd.DatetimeIndex) -> np.ndarray:
    """Giorni (di borsa) con l'oro chiuso tutto il giorno: 25/12, 1/1, Venerdì Santo."""
    if len(g) == 0:
        return np.zeros(0, bool)
    md = np.asarray(g.month * 100 + g.day)
    vs = _venerdi_santi(range(int(g.year.min()) - 1, int(g.year.max()) + 2))
    return np.isin(md, [1225, 101]) | np.asarray(g.isin(vs))


def oro_aperto(idx) -> np.ndarray:
    """Candele orarie (inizio, UTC) con l'oro vero aperto: giorno di borsa (dalle 17:00 alle 17:00 di New York, come
    dati.Base) da lunedì a venerdì, fuori dalla pausa delle 17-18 di New York, non nelle feste."""
    ny = pd.DatetimeIndex(idx).tz_localize("UTC").tz_convert("America/New_York")
    g = (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)
    return np.asarray((ny.hour != 17) & (g.dayofweek < 5)) & ~_festa(g)


def giorno_aperto(idx) -> np.ndarray:
    """Candele giornaliere (giorni UTC) con l'oro aperto: da lunedì a venerdì, non nelle feste."""
    g = pd.DatetimeIndex(idx).normalize()
    return np.asarray(g.dayofweek < 5) & ~_festa(g)


def _aperte(idx, passo_min: int) -> np.ndarray:
    return oro_aperto(idx) if passo_min < 1440 else giorno_aperto(idx)


def prossima_apertura(t, passo_min: int) -> pd.Timestamp:
    """Inizio della prima candela con l'oro aperto dopo quella che comincia a t."""
    passo = pd.Timedelta(minutes=passo_min)
    cand = pd.date_range(pd.Timestamp(t) + passo, periods=24 * 9 if passo_min < 1440 else 12, freq=passo)
    return cand[int(np.argmax(_aperte(cand, passo_min)))]


# ---------------------------------------------------------------- base, mercato e ricordi
class MercatoGara(Mercato):
    """Il Mercato della copia con le 4 ore a confini UTC (00/04/08/12/16/20); gli altri timeframe come l'originale."""

    def __init__(self, B: Base, allinea_4h: str = "utc"):
        super().__init__(B)
        self.allinea_4h = allinea_4h

    def candele(self, tf: int) -> Candele:
        if tf not in self._c:
            self._c[tf] = Candele(self.B, tf, self.allinea_4h if tf == 240 else "borsa")
        return self._c[tf]


_MEMO: dict = {}       # la gara chiama la stessa regola per 4 conti e per i motivi: si calcola una volta
_BASI: dict = {}


def _impronta(df: pd.DataFrame) -> tuple:
    if df is None or len(df) == 0:
        return (0,)
    c = df["close"].to_numpy(float)
    return (len(df), int(pd.Timestamp(df.index[0]).value), int(pd.Timestamp(df.index[-1]).value), float(c[-1]),
            float(np.nansum(c)))


def _ricorda(cache: dict, chiave, valore, max_voci: int = 64):
    while len(cache) >= max_voci:
        cache.pop(next(iter(cache)))
    cache[chiave] = valore
    return valore


def mercato(df: pd.DataFrame, passo_min: int, allinea_4h: str = "utc", fantasma: bool = True) -> MercatoGara:
    """Base con le sole candele dell'oro aperto, più la candela fantasma, e il suo Mercato (uno per tutte le regole)."""
    chiave = (passo_min, allinea_4h, fantasma) + _impronta(df)
    if chiave in _BASI:
        return _BASI[chiave]
    d = df[["open", "high", "low", "close", "volume"]].astype(float)
    d = d[_aperte(d.index, passo_min)]
    if fantasma and len(df):
        c = float(d["close"].iloc[-1]) if len(d) else float(df["close"].iloc[-1])
        t = prossima_apertura(df.index[-1], passo_min)
        d = pd.concat([d, pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 0.0}, index=[t])])
    d.index = pd.DatetimeIndex(d.index, name="tempo")
    return _ricorda(_BASI, chiave, MercatoGara(Base(d, passo_min, "PAXG/EUR con l'oro aperto"), allinea_4h), 8)


# ---------------------------------------------------------------- dalle operazioni ai pesi della gara
def pesi_da_operazioni(T: pd.DataFrame, I: Intenzioni, B: Base, idx, esposizione: bool, passo_min: int):
    """Pesi sul calendario della gara (idx, tutte le candele di PAXG) e i giri con i loro testi. Vedi le decisioni 3,
    4 e 6 in cima a questa parte."""
    n = len(idx)
    w = np.zeros(n)
    giri: list = []
    if n == 0 or T is None or T.empty:
        return w, giri
    tt = pd.DatetimeIndex(idx).values.astype("datetime64[ns]").astype(np.int64)
    passo = passo_min * MIN
    ultimo = int(tt[-1])
    for r in T.itertuples(index=False):
        t_in = int(B.t[r.i_in])
        if r.tipo == 0:                                   # a mercato: deciso sulla candela prima dell'esecuzione
            if t_in - passo > ultimo:
                continue                                  # si eseguirà più avanti (adesso l'oro è chiuso)
            a = int(np.searchsorted(tt, t_in, "left")) - 1
            px = float(B.c[r.i_in - 1]) if r.i_in > 0 else float(r.px_in)
            k = int(r.k)
            st = I.stop_px2[k] if (I.lato[k] == 0 and r.lato < 0) else I.stop_px[k]
            dist = abs(px - st) if np.isfinite(st) else float(I.stop_dist[k])
            t_dec = int(B.t[r.i_in - 1]) if r.i_in > 0 else t_in
        else:                                             # ordine in attesa: si sa a candela chiusa
            if t_in > ultimo:
                continue
            a = int(np.searchsorted(tt, t_in, "left"))
            px, dist, t_dec = float(r.px_in), float(r.R_dist), t_in
        a = max(a, 0)
        t_o = None if r.uscita == "fine dati" else int(B.t[r.i_out])
        if t_o is None:
            b = n
        elif r.uscita == "segnale":                       # all'apertura dopo il segnale: come un ordine a mercato
            b = n if t_o - passo > ultimo else int(np.searchsorted(tt, t_o, "left")) - 1
        else:                                             # stop, obiettivo, tempo: alla chiusura della candela
            b = n if t_o > ultimo else int(np.searchsorted(tt, t_o, "left"))
        f = 1.0 if (esposizione or not (np.isfinite(dist) and dist > 0)) else min(1.0, RISCHIO * px / dist)
        peso = r.lato * round(f, 4)
        if b > a:
            w[a:b] = peso
        entrata, _, uscita = str(r.perche).partition(". USCITA: ")
        giri.append({"a": a, "b": b, "lato": int(r.lato), "peso": peso, "px_in": float(r.px_in), "stop": float(r.stop),
                     "obiettivo": float(r.obiettivo), "uscita": r.uscita, "px_out": float(r.px_out), "t_in": t_in,
                     "t_out": t_o, "t_dec": t_dec,
                     "entrata": entrata.replace("ENTRATA: ", "", 1).replace(" $", " €"),
                     "testo_uscita": uscita.replace(" $", " €")})
    return w, giri


# ---------------------------------------------------------------- le combinazioni in gara
# Soprannomi: monete e nomi d'oro, una per famiglia, con il timeframe accanto («Ducato 1h»), come vuole l'app
# («nomi d'oro per quelle sull'oro: Aurea, Lingotto»).
FAMIGLIE = {   # id breve, nome, funzione della copia, esposizione 1x, soprannome, fonte, regola in una riga
    "candele_atr": ("atr", "Candele ATR", candele_atr, False, "Scudo", "reel DgKTEFaR3RZ",
                    "candela che si allontana di oltre k ATR dalla chiusura prima; stop 1 ATR, 2R, fuori dopo 20 candele"),
    "donchian": ("donchian", "Canale di Donchian 20 + EMA 200", donchian, False, "Ducato", "TradeIQ tSTd_kvNFGw",
                 "chiusura oltre il canale di 20 candele nel verso della EMA 200; stop 1,5 ATR"),
    "ema_incrocio": ("ema", "Incrocio EMA 9/21 con EMA 200", ema_incrocio, False, "Zecchino", "TradeIQ tSTd_kvNFGw",
                     "EMA 9 incrocia la EMA 21 nel verso della EMA 200; stop 1,5 ATR"),
    "fascia_asiatica": ("fascia", "Rottura della fascia asiatica", fascia_asiatica, False, "Sovrano",
                        "Photon Trading 2ZnKaihQoVo",
                        "chiusura oltre la fascia 2-8 di Londra fra le 8 e le 12; una al giorno"),
    "notte_asiatica": ("notte", "Notte asiatica", notte_asiatica, True, "Bisante", "classica",
                       "long dalle 18:00 alle 2:00 di New York"),
    "salto_lunedi": ("lunedi", "Salto del lunedì", salto_lunedi, False, "Marengo", "5zJIWf5EzPI, adattata all'oro",
                     "salto della riapertura oltre k ATR: si scommette che si richiuda entro il lunedì"),
    "struttura": ("struttura", "Struttura con massimi e minimi crescenti", struttura, False, "Fiorino",
                  "reel DfnFvTKKw_K (@tradesbysci)",
                  "massimi e minimi crescenti e rottura dell'ultimo massimo: long (specchio short); stop sull'ultimo swing"),
    "tartarughe": ("tartarughe", "Tartarughe 20/10", tartarughe, False, "Doblone", "H_w4c63UF2c",
                   "rottura del massimo di 20 candele, stop 2 ATR e stop che segue sul minimo di 10"),
    "ttfm": ("ttfm", "TTFM (TTrades Fractal Model)", ttfm, False, "Genovino", "TTrades TNybDCtwBnc",
             "bias dalla candela di ieri, CISD nel punto d'interesse, stop sul minimo protetto, obiettivo 2R"),
    "volume_profile": ("volume", "Livelli del volume profile", volume_profile, False, "Sterlina",
                       "Syndicate Trading 3TQ-oZpvaxs",
                       "chiusura sotto il POC di ieri: short; spazzata e rimbalzo dal POC: long; obiettivi del video o 2R"),
    "fattori_oro": ("fattori", "Fattori dell'oro: tasso reale USA", fattori_oro, True, "Carato",
                    "reel DcamiNQojZT (@maleighfreestone)",
                    "oro tenuto quando il tasso reale USA a 10 anni è sotto la sua media di 100 giorni"),
    "media_200": ("media200", "Media di 200 giorni", media_200, True, "Pepita", "classica",
                  "oro tenuto quando chiude sopra la media di 200 giorni"),
}
# famiglia, timeframe, variante; poi i numeri d'esame dell'altra chat (XAUUSD in dollari, 2024-01-01 -> 2026-10,
# costi MetaTrader, rischio 1% con leva fino a 20): operazioni, rendimento annuo dopo i costi, esame passato
_ELENCO = [
    ("candele_atr", "1h", "V1+BP", 585, -0.0873, False), ("donchian", "1h", "V1", 367, 0.1991, True),
    ("ema_incrocio", "1h", "V1+BP", 139, 0.0262, False), ("fascia_asiatica", "1h", "V1", 389, 0.0211, False),
    ("notte_asiatica", "1h", "V1", 721, 0.1902, False), ("salto_lunedi", "1h", "V1", 4, 0.0056, False),
    ("struttura", "1h", "V1", 221, 0.1364, True), ("tartarughe", "1h", "V1+BP", 316, 0.0895, False),
    ("ttfm", "1h", "V2", 83, -0.024, False), ("volume_profile", "1h", "V1+BP", 233, 0.0483, False),
    ("candele_atr", "4h", "V2", 171, -0.0368, False), ("donchian", "4h", "V1", 88, 0.1691, True),
    ("ema_incrocio", "4h", "V2", 75, 0.0833, True), ("struttura", "4h", "V3", 54, -0.0056, False),
    ("tartarughe", "4h", "V1", 105, 0.1619, True), ("volume_profile", "4h", "V1", 352, 0.0704, False),
    ("candele_atr", "1g", "V1", 73, 0.0301, False), ("donchian", "1g", "V2", 38, 0.0898, True),
    ("ema_incrocio", "1g", "V1", 13, 0.1413, False), ("fattori_oro", "1g", "V1", 19, 0.104, False),
    ("media_200", "1g", "V1", 1, -0.0079, False), ("struttura", "1g", "V2", 14, 0.0107, False),
    ("tartarughe", "1g", "V1", 17, 0.0509, False),
]
# Varianti scelte di nuovo dall'esame sui minuti completi (chat dell'oro, 15/12/2026: scelta sul 2020-2023, esame
# 1/1/2024 -> 14/12/2026), in gara IN PIÙ accanto alle 23: famiglia, timeframe, variante; annuo prima e dopo i costi e
# operazioni nell'esame sui minuti; esame passato; annuo dopo i costi della stessa variante sulle candele orarie
# (esame fino al 15/10/2026). In gara girano sulle candele orarie come le altre.
_ELENCO_MINUTI = [
    ("tartarughe", "1h", "V1", 0.598, 0.480, 416, True, 0.283),
    ("donchian", "1h", "V1+BP", 0.331, 0.243, 301, True, 0.179),
    ("ema_incrocio", "1h", "V1", 0.332, 0.230, 396, False, 0.265),
    ("struttura", "1h", "V2", 0.101, 0.059, 336, False, 0.067),
    ("candele_atr", "1h", "V2", 0.122, -0.024, 831, False, -0.100),
    ("struttura", "4h", "V1", 0.017, 0.002, 67, False, -0.007),
]
# Fuori dalla gara: «oro comprato e tenuto» 1g (c'è già il confronto «oro», PAXG tenuto) e le aperture di New York e
# del COMEX a 1 ora (servono i minuti; la variante nuova del COMEX resta alla gara al minuto della chat dell'oro).


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%".replace(".", ",")


def variante_in_parole(fam: str, var: str) -> str:
    base = "V1" if var == "V1+BP" else var
    return VARIANTI.get(fam, {}).get(base, base) + (" + filtri di Biz Pov" if var == "V1+BP" else "")


def _funzione(sid: str):
    def f(dati: dict) -> pd.DataFrame:
        return pesi(sid, dati)
    f.__name__ = f"pesi_{sid}"
    return f


COMBINAZIONI: list = []
for _fam, _tf, _var, _op, _annuo, _passa in _ELENCO:
    _breve, _nome, _f, _esp, _sopr, _fonte, _riga = FAMIGLIE[_fam]
    COMBINAZIONI.append({
        "id": f"v_oro_{_breve}_{_tf}", "famiglia": _fam, "tf": _tf, "variante": _var,
        "tf_gara": "1d" if _tf == "1g" else "1h", "mercati": [MERCATO, TASSO] if _fam == "fattori_oro" else [MERCATO],
        "esposizione": _esp, "soprannome": f"{_sopr} {_tf}", "nome": f"{_nome} sull'oro a {_TF_PAROLE[_tf]}",
        "riga": _riga, "origine": f"Ricerca sull'oro del 15/12/2026 ({_fonte})",
        "descrizione": (f"{_riga[0].upper() + _riga[1:]}; {variante_in_parole(_fam, _var)}. Sull'oro in dollari "
                        f"2024-2026 l'altra chat ha misurato {_pct(_annuo)} l'anno dopo i costi con {_op} operazioni"
                        f"{' (esame passato)' if _passa else ''}. In gara: PAXG in euro come CFD, "
                        f"{'1× i 100 € quando è dentro' if _esp else 'rischio 1% per operazione, al massimo 1× i 100 €'}"
                        ", decisioni solo con l'oro vero aperto."),
        "esame": {"operazioni": _op, "annuo_netto": _annuo, "passa": _passa},
        "f": _funzione(f"v_oro_{_breve}_{_tf}"),
    })
for _fam, _tf, _var, _prima, _dopo, _op, _passa, _ore in _ELENCO_MINUTI:
    _breve, _nome, _f, _esp, _sopr, _fonte, _riga = FAMIGLIE[_fam]
    _id = f"v_oro_{_breve}_{_tf}_min"
    COMBINAZIONI.append({
        "id": _id, "famiglia": _fam, "tf": _tf, "variante": _var, "tf_gara": "1h", "mercati": [MERCATO],
        "esposizione": _esp, "soprannome": f"{_sopr} {_tf} M",
        "nome": f"{_nome} sull'oro a {_TF_PAROLE[_tf]}, variante scelta coi minuti",
        "riga": _riga, "origine": f"Esame sui minuti dell'oro del 15/12/2026 ({_fonte})",
        "descrizione": (f"{_riga[0].upper() + _riga[1:]}; {variante_in_parole(_fam, _var)}. Variante scelta dall'esame "
                        f"sui minuti (1/1/2024 → 14/12/2026): {_pct(_prima)} → {_pct(_dopo)} l'anno prima e dopo i "
                        f"costi, {_op} operazioni{', esame passato' if _passa else ''}. Quei numeri vengono "
                        f"dall'esecuzione minuto per minuto; in gara gira sulle candele orarie come le altre, dove "
                        f"dentro l'ora conta il caso peggiore: sulle ore la stessa variante ha fatto {_pct(_ore)} l'anno. "
                        "In gara: PAXG in euro come CFD, rischio 1% per operazione, al massimo 1× i 100 €, decisioni "
                        "solo con l'oro vero aperto."),
        "esame": {"operazioni": _op, "annuo_netto": _dopo, "annuo_lordo": _prima, "passa": _passa,
                  "base": "minuti"},
        "esame_ore": {"annuo_netto": _ore},
        "f": _funzione(_id),
    })
PER_ID = {c["id"]: c for c in COMBINAZIONI}
SOPRANNOMI = {c["id"]: c["soprannome"] for c in COMBINAZIONI}


def serie_tasso(df: pd.DataFrame) -> pd.Series:
    """Dal mercato di solo segnale (candele piatte) alla serie che fattori_oro chiede a fred()."""
    s = pd.Series(df["close"].to_numpy(float), index=pd.DatetimeIndex(df.index).normalize(), name="valore")
    return s[~s.index.duplicated(keep="last")].dropna()


def calcola(sid: str, dati: dict) -> dict:
    """Operazioni e pesi di una combinazione sui dati della gara (solo candele chiuse). Si ricorda i risultati."""
    c = PER_ID[sid]
    df = dati[MERCATO]
    chiave = (sid,) + _impronta(df) + (_impronta(dati.get(TASSO)) if TASSO in c["mercati"] else ())
    if chiave in _MEMO:
        return _MEMO[chiave]
    passo = 1440 if c["tf"] == "1g" else 60
    M = mercato(df, passo)
    if c["famiglia"] == "fattori_oro":
        _SERIE[_NOME_SERIE] = serie_tasso(dati[TASSO])
    vb = "V1" if c["variante"] == "V1+BP" else c["variante"]
    I, R = FAMIGLIE[c["famiglia"]][2](M, TF_MIN[c["tf"]], vb)
    R.bp = c["variante"] == "V1+BP"
    T = esegui(M.B, I, R)
    w, giri = pesi_da_operazioni(T, I, M.B, df.index, c["esposizione"], passo)
    W = pd.DataFrame({m: (w if m == MERCATO else 0.0) for m in c["mercati"]}, index=df.index)
    return _ricorda(_MEMO, chiave, {"W": W, "giri": giri, "T": T, "B": M.B})


def pesi(sid: str, dati: dict) -> pd.DataFrame:
    """La funzione che la gara chiama: pesi decisi sulle candele chiuse (ORO_EUR; il tasso, se c'è, a 0)."""
    return calcola(sid, dati)["W"].copy()


# ---------------------------------------------------------------- frasi per centro/motivi.py
_GIORNI_SETT = ["lun", "mar", "mer", "gio", "ven", "sab", "dom"]


def _quando(t_ns: int, orario: bool) -> str:
    t = pd.Timestamp(int(t_ns)).tz_localize("UTC").tz_convert("Europe/Rome")
    return f"{_GIORNI_SETT[t.dayofweek]} {t:%d/%m}" + (f" alle {t:%H:%M}" if orario else "")


def _euro(x: float) -> str:
    return f"{_p(x)} €" if np.isfinite(x) else "-"


def spiega(sid: str, dati: dict, idx) -> tuple[list, str]:
    """Per centro/motivi.spiega: una frase per ogni candela chiusa di idx (cosa ha deciso la regola) e cosa serve
    per la prossima mossa."""
    c = PER_ID[sid]
    r = calcola(sid, dati)
    tutte = r["W"].index
    orario = c["tf"] != "1g"
    aperto = _aperte(tutte, 1440 if not orario else 60)
    giri = r["giri"]
    attivo = np.full(len(tutte), -1)
    entra, esce = {}, {}
    for j, g in enumerate(giri):
        if g["b"] > g["a"]:
            attivo[g["a"]:g["b"]] = j
            entra[g["a"]] = j
            if g["b"] < len(tutte):
                esce[g["b"]] = j
    pos = pd.Series(np.arange(len(tutte)), index=tutte)
    frasi = []
    for t in idx:
        i = int(pos.get(t, -1))
        if i < 0:
            frasi.append("")
            continue
        parti = []
        if i in esce and attivo[i] != esce[i]:
            g = giri[esce[i]]
            parti.append(f"chiude {'il long' if g['lato'] > 0 else 'lo short'}: {g['testo_uscita']} €")
        if i in entra:
            g = giri[entra[i]]
            verbo = "compra l'oro" if g["lato"] > 0 else "va short sull'oro"
            salto = pd.Timestamp(tutte[i]).value - g["t_dec"] > (60 if orario else 1440) * MIN
            nota = f" (segnale di {_quando(g['t_dec'], orario)}, eseguito alla riapertura dell'oro)" if salto else ""
            parti.append(f"{verbo}, peso {_p(abs(g['peso']))}: {g['entrata']}{nota}")
        if not parti:
            if attivo[i] >= 0:
                g = giri[attivo[i]]
                livelli = "".join([f", stop {_euro(g['stop'])}" if np.isfinite(g["stop"]) else "",
                                   f", obiettivo {_euro(g['obiettivo'])}" if np.isfinite(g["obiettivo"]) else ""])
                parti.append(f"tiene {'il long' if g['lato'] > 0 else 'lo short'} (peso {_p(abs(g['peso']))}) dal "
                             f"{_quando(g['t_in'], orario)} a {_euro(g['px_in'])}{livelli}")
            elif not aperto[i]:
                parti.append("oro chiuso (fine settimana, festa" + (" o pausa delle 17-18 di New York" if orario else "")
                             + "): nessuna decisione")
            else:
                parti.append(f"nessun segnale: {c['riga']}")
        frasi.append("; ".join(parti))
    return frasi, _serve(c, r, attivo, tutte, orario, dati)


def _serve(c: dict, r: dict, attivo: np.ndarray, tutte, orario: bool, dati: dict) -> str:
    if len(tutte) == 0:
        return ""
    var = variante_in_parole(c["famiglia"], c["variante"])
    j = attivo[-1]
    dentro = j >= 0
    if c["famiglia"] == "media_200":
        cc = r["B"].c[:-1]                                 # chiusure dei giorni con l'oro aperto (senza la fantasma)
        m = sma(cc, 200)[-1] if len(cc) else np.nan
        testo = (f"{'Vende' if dentro else 'Compra'} se l'oro chiude {'sotto' if dentro else 'sopra'} la media di 200 "
                 f"giorni (oggi {_euro(m)}; ultima chiusura {_euro(cc[-1] if len(cc) else np.nan)}).")
    elif c["famiglia"] == "fattori_oro":
        s = serie_tasso(dati[TASSO]) if TASSO in dati else pd.Series(dtype=float)
        m = s.rolling(100, min_periods=100).mean()
        ult = f"{_p(s.iloc[-1])}% del {s.index[-1]:%d/%m/%Y}" if len(s) else "nessun dato"
        testo = (f"{'Vende' if dentro else 'Compra'} quando il tasso reale USA a 10 anni torna "
                 f"{'sopra' if dentro else 'sotto'} la sua media di 100 giorni ({_p(m.iloc[-1]) if len(s) else '-'}%; "
                 f"ultimo valore {ult}).")
    elif c["famiglia"] == "notte_asiatica":
        testo = ("Chiude alle 2:00 di New York." if dentro else
                 "Compra alla riapertura delle 18:00 di New York (da domenica a giovedì sera) e chiude alle 2:00.")
    elif dentro:
        g = r["giri"][j]
        if c["esposizione"]:
            testo = f"Resta dentro finché vale la regola ({var}), poi chiude."
        else:
            lv = [f"lo stop a {_euro(g['stop'])}" if np.isfinite(g["stop"]) else "",
                  f"l'obiettivo a {_euro(g['obiettivo'])}" if np.isfinite(g["obiettivo"]) else ""]
            lv = " o ".join(x for x in lv if x)
            testo = (f"Chiude se l'oro tocca {lv} (controllo a candela chiusa, uscita all'apertura dopo) "
                     f"o con la regola d'uscita ({var}).") if lv else f"Chiude con la regola d'uscita ({var})."
    else:
        testo = f"Entra quando: {c['riga']} ({var})."
    t_ult = pd.Timestamp(tutte[-1])
    passo = 60 if orario else 1440
    if not _aperte(pd.DatetimeIndex([t_ult]), passo)[0]:
        testo += f" L'oro vero riapre {_quando(prossima_apertura(t_ult, passo).value, orario)}: fino ad allora niente decisioni."
    return testo


# ---------------------------------------------------------------- dati per lo storico (solo sul PC) e tasso reale
def orari_storici() -> pd.DataFrame:
    """ORO_EUR a 1 ora per lo storico della gara: XAUUSD / EURUSD di Dukascopy (dati/), messo sul calendario di 24 ore
    su 24 di PAXG con candele piatte, come torneo/gara.carica_giornalieri fa per i giorni."""
    def leggi(nome):
        df = pd.read_csv(os.path.join(LAB, "dati", nome), parse_dates=["tempo"])
        return df.drop_duplicates("tempo").set_index("tempo").sort_index()
    xau, eur = leggi("XAUUSD_1h.csv"), leggi("EURUSD_1h.csv")
    fx = eur["close"].reindex(xau.index).ffill()
    oro = xau[["open", "high", "low", "close"]].div(fx, axis=0)
    oro["volume"] = xau["volume"]
    oro = oro.dropna()
    ore = pd.date_range(oro.index[0], oro.index[-1], freq="h", name="tempo")
    c = oro["close"].reindex(ore).ffill()
    piene = oro.reindex(ore)
    for col in ("open", "high", "low"):
        piene[col] = piene[col].fillna(c)
    piene["close"] = c
    piene["volume"] = piene["volume"].fillna(0.0)
    return piene.astype(float)


def _piatte(s: pd.Series) -> pd.DataFrame:
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return pd.DataFrame({"open": s, "high": s, "low": s, "close": s, "volume": 0.0}).rename_axis("tempo").astype(float)


def tasso_storico() -> pd.DataFrame:
    """Tasso reale USA a 10 anni dal 2003 (FRED DFII10, torneo/dati_lunghi/serie): storico e prima cache della gara."""
    p = os.path.join(LAB, "torneo", "dati_lunghi", "serie", _NOME_SERIE)
    s = pd.read_csv(p, parse_dates=["tempo"]).set_index("tempo")["valore"]
    return _piatte(pd.to_numeric(s, errors="coerce"))


URL_TESORO = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
              "{anno}/all?type=daily_treasury_real_yield_curve&field_tdr_date_value={anno}&page&_format=csv")
URL_FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10&cosd={dal}"


def _testo_url(url: str, secondi: int = 40) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "centro-trading/1.0 (dati pubblici)"})
    with urllib.request.urlopen(req, timeout=secondi) as risposta:
        return risposta.read().decode("utf-8", "replace")


def scarica_tasso_reale(fonte: str = "auto") -> pd.DataFrame:
    """Tasso reale USA a 10 anni degli ultimi due anni, senza chiave: Tesoro USA (curva dei rendimenti reali, prima
    scelta) o FRED DFII10 (riserva: è la stessa serie). Candele piatte per la cache della gara. Errore se nessuna
    fonte risponde: chi chiama tiene la cache che ha."""
    oggi = pd.Timestamp.now("UTC").tz_localize(None)
    errori = []
    if fonte in ("auto", "tesoro"):
        try:
            parti = []
            for anno in (oggi.year - 1, oggi.year):
                t = pd.read_csv(io.StringIO(_testo_url(URL_TESORO.format(anno=anno))))
                parti.append(pd.Series(pd.to_numeric(t["10 YR"], errors="coerce").to_numpy(),
                                       index=pd.to_datetime(t["Date"], format="%m/%d/%Y")))
            return _piatte(pd.concat(parti))
        except Exception as e:  # noqa: BLE001
            errori.append(f"Tesoro USA: {type(e).__name__}: {e}")
    if fonte in ("auto", "fred"):
        try:
            dal = (oggi - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
            t = pd.read_csv(io.StringIO(_testo_url(URL_FRED.format(dal=dal))))
            return _piatte(pd.Series(pd.to_numeric(t.iloc[:, 1], errors="coerce").to_numpy(),
                                     index=pd.to_datetime(t.iloc[:, 0])))
        except Exception as e:  # noqa: BLE001
            errori.append(f"FRED: {type(e).__name__}: {e}")
    raise RuntimeError("tasso reale non scaricato: " + "; ".join(errori))


_TENTATIVO = {"ultimo": 0.0}


def ultimo_giorno_atteso(adesso=None) -> pd.Timestamp:
    """Ultimo giorno lavorativo (lun-ven) prima della data di oggi a New York: il Tesoro ne pubblica il tasso la sera
    stessa, e fattori_oro lo usa per la decisione presa alla chiusura di oggi (dato con data prima della candela)."""
    adesso = pd.Timestamp.now("UTC") if adesso is None else pd.Timestamp(adesso)
    adesso = adesso.tz_localize("UTC") if adesso.tzinfo is None else adesso
    g = adesso.tz_convert("America/New_York").tz_localize(None).normalize() - pd.Timedelta(days=1)
    while g.dayofweek >= 5:
        g -= pd.Timedelta(days=1)
    return g


def tasso_per_la_gara(cartella: str, adesso=None, attesa_s: float = 1800.0):
    """Mercato di solo segnale TASSO_REALE_USA per la gara, con la cache in cartella/TASSO_REALE_USA_1d.csv.

    Scarica (scarica_tasso_reale) solo se manca l'ultimo giorno lavorativo atteso, al massimo una volta ogni attesa_s
    nello stesso processo; aggiunge solo i giorni dopo l'ultimo salvato e non riscrive mai quelli vecchi, così i pesi
    passati non cambiano. Senza cache parte dalla serie lunga salvata (sul PC) o dal download (su GitHub: due anni,
    bastano per la media di 100 giorni). Restituisce (candele, errore): se il download non riesce tiene la cache e dà il
    messaggio; solleva l'errore solo se non c'è né cache né download."""
    import time
    p = os.path.join(cartella, f"{TASSO}_1d.csv")
    salvata = os.path.exists(p)
    if salvata:
        vecchia = pd.read_csv(p, index_col=0, parse_dates=True).astype(float).rename_axis("tempo")
    else:
        try:
            vecchia = tasso_storico()
        except Exception:  # noqa: BLE001
            vecchia = None
    errore = None
    manca = vecchia is None or len(vecchia) == 0 or vecchia.index[-1] < ultimo_giorno_atteso(adesso)
    if manca and time.time() - _TENTATIVO["ultimo"] >= attesa_s:
        _TENTATIVO["ultimo"] = time.time()
        try:
            nuova = scarica_tasso_reale()
            if vecchia is not None and len(vecchia):
                nuova = pd.concat([vecchia, nuova[nuova.index > vecchia.index[-1]]])
            vecchia, salvata = nuova, False
        except Exception as e:  # noqa: BLE001
            if vecchia is None:
                raise
            errore = f"{type(e).__name__}: {str(e)[:160]}"
    if vecchia is not None and not salvata:
        vecchia.to_csv(p, index_label="tempo", lineterminator="\n")
    return vecchia, errore
