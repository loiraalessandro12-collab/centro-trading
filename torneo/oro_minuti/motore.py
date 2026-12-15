"""Motore di prova unico per l'oro: dalle «intenzioni» delle strategie alle operazioni, con i costi stile MetaTrader.

Regole comuni 5-16 di ricerca/oro_tutte_in_gara_2026-12-15/REGOLE_FISSATE.md:
- ordini a mercato all'apertura della prima candela della base dopo la decisione; ordini in attesa al livello;
- stop e obiettivo nella stessa candela della base → conta lo stop; nella candela d'entrata di un ordine in attesa,
  se si tocca lo stop conta lo stop; candela che apre oltre lo stop → uscita all'apertura;
- una posizione alla volta; uscita a tempo alla chiusura dell'ultima candela prima dell'ora fissata; uscita su
  segnale all'apertura dopo la candela del segnale;
- spread 0,30 $/oncia a operazione, swap per ogni passaggio delle 23:00 di Roma (long 7,5%/360, short 1%/360,
  mercoledì ×3, venerdì-domenica 0), rischio 1% con leva massima 20; esposizione 1× per le strategie senza stop.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import dati as D

SPREAD = 0.30                 # $ per oncia per operazione (andata e ritorno)
SWAP_LONG = 0.075             # all'anno, sul prezzo d'entrata, /360 per notte
SWAP_SHORT = 0.01
RISCHIO = 0.01                # 1% del capitale per operazione
LEVA_MAX = 20.0
CONTO_MT = 10_000.0           # conto d'esempio per le colonne stile MetaTrader
FINE_SCELTA = pd.Timestamp("2024-01-01").value      # prima di questa data: anni per scegliere la variante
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
        righe.append((int(i0), int(B.t[i0]), lato, px_in, stop, tgt, dist, int(i1), t_out, px_out, motivo, perche))
        if R.bp:
            giorni_bp.add(int(B.giorno[i0]))
            sw = notti_swap(np.array([B.t[i0]]), np.array([t_out]))[0] * (SWAP_LONG if lato > 0 else SWAP_SHORT) / 360 * px_in
            if lato * (px_out - px_in) - SPREAD - sw < 0:
                s = int(B.settimana[i0])
                perse_sett[s] = perse_sett.get(s, 0) + 1
    T = pd.DataFrame(righe, columns=["i_in", "t_in", "lato", "px_in", "stop", "obiettivo", "R_dist", "i_out", "t_out",
                                     "px_out", "uscita", "perche"])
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


def con_costi(T: pd.DataFrame, esposizione: bool) -> pd.DataFrame:
    """Aggiunge risultati prima e dopo i costi (normali e doppi), in $/oncia, %, R e % del conto."""
    if T.empty:
        return T
    T = T.copy()
    T["notti"] = notti_swap(T["t_in"].to_numpy(np.int64), T["t_out"].to_numpy(np.int64))
    tasso = np.where(T["lato"] > 0, SWAP_LONG, SWAP_SHORT)
    T["swap_usd_oz"] = T["notti"] * tasso / 360.0 * T["px_in"]
    T["spread_usd_oz"] = SPREAD
    lordo = T["lato"] * (T["px_out"] - T["px_in"])
    T["usd_oz_lordo"] = lordo
    T["usd_oz_netto"] = lordo - SPREAD - T["swap_usd_oz"]
    T["usd_oz_netto2"] = lordo - 2 * SPREAD - 2 * T["swap_usd_oz"]
    T["pct_lordo"] = lordo / T["px_in"] * 100
    T["pct_netto"] = T["usd_oz_netto"] / T["px_in"] * 100
    if esposizione:
        f = np.ones(len(T))
        T["R_lordo"] = np.nan
        T["R_netto"] = np.nan
        T["R_netto2"] = np.nan
    else:
        f = np.minimum(RISCHIO / (T["R_dist"] / T["px_in"]), LEVA_MAX)
        T["R_lordo"] = lordo / T["R_dist"]
        T["R_netto"] = T["usd_oz_netto"] / T["R_dist"]
        T["R_netto2"] = T["usd_oz_netto2"] / T["R_dist"]
    T["leva"] = f
    T["conto_lordo"] = f * lordo / T["px_in"]
    T["conto_netto"] = f * T["usd_oz_netto"] / T["px_in"]
    T["conto_netto2"] = f * T["usd_oz_netto2"] / T["px_in"]
    # colonne stile MetaTrader con un conto da 10.000 $ (rischio 100 $ per operazione, lotto = 100 once)
    if esposizione:
        lotti = np.floor(CONTO_MT / (T["px_in"] * 100) * 100) / 100
    else:
        lotti = np.floor((CONTO_MT * RISCHIO) / (T["R_dist"] * 100) * 100) / 100
        lotti = np.minimum(lotti, np.floor(CONTO_MT * LEVA_MAX / (T["px_in"] * 100) * 100) / 100)
    T["lotti"] = np.maximum(lotti, 0.01)
    T["mt_profitto_lordo"] = lordo * T["lotti"] * 100
    T["mt_spread"] = -SPREAD * T["lotti"] * 100
    T["mt_swap"] = -T["swap_usd_oz"] * T["lotti"] * 100
    T["mt_profitto_netto"] = T["mt_profitto_lordo"] + T["mt_spread"] + T["mt_swap"]
    return T


def _anni(t0: int, t1: int) -> float:
    return max((t1 - t0) / (365.25 * D.GIORNO), 1e-9)


def misure(T: pd.DataFrame, t0: int, t1: int, esposizione: bool, B: D.Base | None = None) -> dict:
    """Misure di un periodo [t0, t1) sulle operazioni con entrata nel periodo; capitale che parte da 100."""
    out = {"operazioni": 0}
    if T.empty:
        return out
    P = T[(T["t_in"] >= t0) & (T["t_in"] < t1)]
    out["operazioni"] = int(len(P))
    anni = _anni(t0, t1)
    out["anni"] = round(anni, 2)
    if len(P) == 0:
        return out
    for suff, col, colr, colpct in (("lordo", "conto_lordo", "R_lordo", "pct_lordo"),
                                    ("netto", "conto_netto", "R_netto", "pct_netto"),
                                    ("netto2", "conto_netto2", "R_netto2", None)):
        r = P[col].to_numpy(float)
        eq = 100 * np.cumprod(1 + r)
        if esposizione and B is not None:
            dd = _calo_esposizione(B, P, col)
        else:
            picco = np.maximum.accumulate(np.r_[100.0, eq])
            dd = float(-(np.r_[100.0, eq] / picco - 1).min())
        fin = float(eq[-1])
        out[f"annuo_{suff}"] = (fin / 100) ** (1 / anni) - 1 if fin > 0 else -1.0
        out[f"calo_{suff}"] = dd
        out[f"vinte_{suff}"] = float((r > 0).mean())
        if not esposizione:
            out[f"R_medio_{suff}"] = float(P[colr].mean())
        if colpct:
            out[f"pct_medio_{suff}"] = float(P[colpct].mean())
        out[f"usd_oz_medio_{suff}"] = float(P[{"lordo": "usd_oz_lordo", "netto": "usd_oz_netto",
                                               "netto2": "usd_oz_netto2"}[suff]].mean())
    out["long_quota"] = float((P["lato"] > 0).mean())
    out["anni_in_perdita"] = int(sum(1 for _, g in P.groupby(pd.to_datetime(P["t_in"]).dt.year)
                                     if np.prod(1 + g["conto_netto"].to_numpy()) < 1))
    out["anni_con_operazioni"] = int(pd.to_datetime(P["t_in"]).dt.year.nunique())
    return out


def _calo_esposizione(B: D.Base, P: pd.DataFrame, col: str) -> float:
    """Calo massimo segnando le posizioni a mercato a ogni chiusura (serve per l'oro tenuto e le strategie lunghe)."""
    eq_prec, valori = 100.0, [100.0]
    costo = {"conto_lordo": 0.0, "conto_netto": 1.0, "conto_netto2": 2.0}[col]
    for _, r in P.iterrows():
        a, b = int(r["i_in"]), int(r["i_out"])
        path = r["lato"] * (B.c[a:b + 1] / r["px_in"] - 1) - costo * SPREAD / r["px_in"]
        valori.extend(list(eq_prec * (1 + path)))
        eq_prec = eq_prec * (1 + r[col])
        valori.append(eq_prec)
    v = np.asarray(valori)
    return float(-(v / np.maximum.accumulate(v) - 1).min())


# ------------------------------------------------------------------------------------------ entrate a caso
def casuali(B: D.Base, T: pd.DataFrame, giorni: int, ripetizioni: int = 100, seme: int = 7) -> np.ndarray:
    """Per ogni ripetizione: stesse operazioni (verso, distanza di stop e obiettivo, durata in candele della base)
    con l'entrata in una candela a caso fra l'entrata vera e le 'giorni' × 24 ore dopo (mai prima del segnale vero:
    un'entrata prima saprebbe già il movimento che ha fatto nascere il segnale; aggiunta 15 delle regole).
    Restituisce una matrice ripetizioni × operazioni con il risultato in R dopo i costi."""
    if T.empty:
        return np.zeros((ripetizioni, 0))
    rng = np.random.default_rng(seme)
    i_in = T["i_in"].to_numpy(np.int64)
    lato = T["lato"].to_numpy(np.int64)
    dist = T["R_dist"].to_numpy(float)
    tgt_d = np.abs(T["obiettivo"].to_numpy(float) - T["px_in"].to_numpy(float))
    dur = (T["i_out"].to_numpy(np.int64) - i_in + 1).clip(1, None)
    # candele della base dove si può entrare: dall'entrata vera alle 'giorni' × 24 ore dopo (in candele della base)
    span = max(1, giorni * 1440 // B.passo_min)
    lo = i_in.copy()
    hi = np.minimum(i_in + span, B.n - dur)
    lo = np.minimum(lo, hi)
    out = np.empty((ripetizioni, len(T)))
    for r in range(ripetizioni):
        i0 = lo + (rng.random(len(T)) * (hi - lo + 1)).astype(np.int64)
        i0 = np.minimum(i0, hi)
        out[r] = _fisse(B, i0, lato, dist, tgt_d, dur)
    return out


def _fisse(B: D.Base, i0, lato, dist, tgt_d, dur) -> np.ndarray:
    """Operazioni con stop e obiettivo fissi e uscita a tempo dopo 'dur' candele; risultato in R dopo i costi."""
    n = len(i0)
    px = B.o[i0]
    stop = px - lato * dist
    tgt = px + lato * tgt_d                      # nan se niente obiettivo
    px_out = np.empty(n)
    i_out = np.empty(n, np.int64)
    ordine = np.argsort(dur, kind="stable")
    ds = dur[ordine]
    a = 0
    while a < n:
        resto = ds[a:]
        ok = np.arange(1, len(resto) + 1) * resto <= 2_000_000      # blocchi da al massimo 2 milioni di celle
        quanti = len(resto) if ok.all() else max(1, int(np.argmin(ok)))
        blocco = ordine[a:a + quanti]
        L = int(dur[blocco].max())
        ar = np.arange(L)
        idx = np.minimum(i0[blocco, None] + ar[None, :], B.n - 1)
        valido = ar[None, :] < dur[blocco, None]
        lo_, hi_, op_ = B.l[idx], B.h[idx], B.o[idx]
        s = lato[blocco, None] > 0
        st = stop[blocco, None]
        tg = tgt[blocco, None]
        hs = np.where(s, lo_ <= st, hi_ >= st) & valido
        ht = np.where(s, hi_ >= tg, lo_ <= tg) & valido
        ks = np.where(hs.any(1), hs.argmax(1), L + 1)
        kt = np.where(ht.any(1), ht.argmax(1), L + 1)
        esce_stop = (ks <= kt) & (ks <= L)
        esce_tgt = ~esce_stop & (kt <= L)
        riga = np.arange(len(blocco))
        k_s = np.minimum(ks, L - 1)
        op_k = op_[riga, k_s]
        st1 = stop[blocco]
        px_stop = np.where(k_s > 0, np.where(lato[blocco] > 0, np.minimum(op_k, st1), np.maximum(op_k, st1)), st1)
        k_fine = dur[blocco] - 1
        px_tempo = B.c[np.minimum(i0[blocco] + k_fine, B.n - 1)]
        px_out[blocco] = np.where(esce_stop, px_stop, np.where(esce_tgt, tgt[blocco], px_tempo))
        i_out[blocco] = i0[blocco] + np.where(esce_stop, k_s, np.where(esce_tgt, np.minimum(kt, L - 1), k_fine))
        a += quanti
    t_in = B.t[i0]
    t_out = B.t[i_out] + B.passo
    notti = notti_swap(t_in, t_out)
    swap = notti * np.where(lato > 0, SWAP_LONG, SWAP_SHORT) / 360.0 * px
    return (lato * (px_out - px) - SPREAD - swap) / dist


def percentile(vero: float, matrice: np.ndarray, maschera: np.ndarray) -> float | None:
    if matrice.shape[1] == 0 or maschera.sum() == 0 or np.isnan(vero):
        return None
    medie = matrice[:, maschera].mean(axis=1)
    return float((medie < vero).mean() * 100)
