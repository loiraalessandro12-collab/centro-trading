"""Dati dell'oro (XAUUSD Dukascopy, bid, ora UTC) e candele di ogni timeframe.

Regole in ricerca/oro_tutte_in_gara_2026-12-15/REGOLE_FISSATE.md (regole comuni 1-4):
- giorno di borsa = dalle 17:00 alle 17:00 di New York (come il giorno di un broker MetaTrader su GMT+2/+3);
- candele da 1 minuto a 1 ora sull'orologio, 4 ore dalle 17:00 di New York, giorno = giorno di borsa;
- il giornaliero lungo (dal 2012) ha giorni UTC: la candelina della domenica sera si unisce al lunedì.

Tutti i tempi sono interi in nanosecondi UTC (int64): veloci da confrontare e senza fusi da ricordare.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CART_MINUTI = os.path.join(LAB, "torneo", "dati_indici", "XAU_1m")
FILE_ORARI = os.path.join(LAB, "dati", "XAUUSD_1h.csv")
FILE_GIORNI = os.path.join(LAB, "torneo", "dati", "XAU_USD_1d.csv")
CART_FRED = os.path.join(LAB, "torneo", "dati_lunghi", "serie")
MIN = 60_000_000_000                     # un minuto in nanosecondi
ORA = 60 * MIN
GIORNO = 1440 * MIN


def mesi_minuti() -> list[str]:
    """Mesi completi al minuto presenti (i '.parziale' non contano)."""
    return sorted(os.path.basename(f)[:7] for f in glob.glob(os.path.join(CART_MINUTI, "????-??.csv")))


def carica_minuti(mesi: list[str] | None = None) -> pd.DataFrame:
    mesi = mesi if mesi is not None else mesi_minuti()
    parti = [pd.read_csv(os.path.join(CART_MINUTI, f"{m}.csv"), parse_dates=["tempo"]) for m in mesi]
    if not parti:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.concat(parti).drop_duplicates("tempo").set_index("tempo").sort_index()
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def carica_orari() -> pd.DataFrame:
    df = pd.read_csv(FILE_ORARI, parse_dates=["tempo"]).drop_duplicates("tempo").set_index("tempo").sort_index()
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def carica_giornalieri() -> pd.DataFrame:
    """Giornaliero lungo (giorni UTC): la candelina della domenica sera va nel lunedì dopo."""
    df = pd.read_csv(FILE_GIORNI, parse_dates=["tempo"]).drop_duplicates("tempo").set_index("tempo").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    giorno = df.index.to_series()
    dom = giorno.dt.dayofweek == 6
    giorno[dom] = giorno[dom] + pd.Timedelta(days=1)
    df = df[giorno.dt.dayofweek < 5].groupby(giorno[giorno.dt.dayofweek < 5].values).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    df.index.name = "tempo"
    return df


def fred(nome: str) -> pd.Series:
    s = pd.read_csv(os.path.join(CART_FRED, nome), parse_dates=["tempo"]).set_index("tempo")["valore"]
    return pd.to_numeric(s, errors="coerce").dropna()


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

    def __init__(self, base: Base, tf_min: int):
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
            chiave = base.giorno * 10_000 + base.min_giorno // tf_min
            cambi = np.flatnonzero(np.diff(chiave)) + 1
            prima = np.r_[0, cambi]
            ultima = np.r_[cambi, base.n] - 1
            self.prima, self.ultima = prima, ultima
            self.o = base.o[prima]
            self.c = base.c[ultima]
            self.h = np.maximum.reduceat(base.h, prima)
            self.l = np.minimum.reduceat(base.l, prima)
            self.v = np.add.reduceat(base.v, prima)
            self.start = base.inizio_giorno[prima] + (base.min_giorno[prima] // tf_min) * tf_min * MIN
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
