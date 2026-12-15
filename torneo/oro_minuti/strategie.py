"""Le strategie sull'oro dei video (più 3 classiche), programmate come scritto in
ricerca/oro_tutte_in_gara_2026-12-15/REGOLE_FISSATE.md (fissate il 15/12/2026 alle 01:29, prima delle prove).

Ogni funzione riceve il Mercato (base + candele), il timeframe in minuti e la variante, e restituisce le Intenzioni
(entrate possibili, ognuna con il suo perché) e le Regole (uscite e filtri). Usa solo candele chiuse: la stessa
funzione serve per la prova sul passato e per la gara dal vivo (si chiama sui dati fino al minuto appena chiuso).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import dati as D
from motore import MAI, Intenzioni, Regole, unisci, vuote

MIN = D.MIN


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


# ============================================================================== S03 / S04 apertura (ORB)
def _orb(M: Mercato, tf: int, var: str, minuti_ny: int, nome: str):
    B = M.B
    giorni, dow = _giorni(B)
    giorni = giorni[dow < 5]
    T0 = D.t_ny(giorni, minuti_ny)
    T1 = T0 + tf * MIN
    a = B.i_da(T0)
    b = B.i_da(T1)
    pieni = (b - a) >= max(1, tf // 2)
    a, b, T0, T1, giorni = a[pieni], b[pieni], T0[pieni], T1[pieni], giorni[pieni]
    if len(a) == 0:
        return vuote(), Regole()
    ok = a < B.n
    o = B.o[np.minimum(a, B.n - 1)]
    c = B.c[np.minimum(b - 1, B.n - 1)]
    h = _riduci(B.h, a, b, np.maximum)
    l = _riduci(B.l, a, b, np.minimum)
    usc = D.t_ny(giorni, 16 * 60)
    ora = _ore(minuti_ny)
    if var in ("V1", "V2"):
        lato = np.sign(c - o).astype(np.int64)
        m = ok & (lato != 0) & (h > l)
        j = np.flatnonzero(m)
        tg = 10.0 if var == "V1" else 2.0
        st = np.where(lato[j] > 0, l[j], h[j])
        perche = [f"la candela d'apertura {nome} ({ora}, {_NOME_TF[tf]}) chiude "
                  f"{'sopra' if s > 0 else 'sotto'} la sua apertura: {'compro' if s > 0 else 'vendo'}, stop "
                  f"{'sotto il minimo' if s > 0 else 'sopra il massimo'} della candela {_p(x)}, obiettivo {tg:.0f}R"
                  for s, x in zip(lato[j], st)]
        I = Intenzioni(t_att=T1[j], lato=lato[j], tipo=np.zeros(len(j)), stop_px=st, tgt_R=np.full(len(j), tg),
                       t_usc=usc[j], gruppo=giorni[j], perche=perche)
    else:
        m = ok & (h > l)
        j = np.flatnonzero(m)
        scad = D.t_ny(giorni[j], 12 * 60)
        I = Intenzioni(t_att=T1[j], lato=np.zeros(len(j)), tipo=np.ones(len(j)), t_scad=scad, liv_long=h[j],
                       liv_short=l[j], stop_px=l[j], stop_px2=h[j], t_usc=usc[j], gruppo=giorni[j],
                       perche=[f"il prezzo rompe il massimo dell'intervallo d'apertura {nome} ({ora}, {_NOME_TF[tf]}) a "
                               f"{_p(x)}: compro, stop sul minimo dell'intervallo {_p(y)}, niente obiettivo"
                               for x, y in zip(h[j], l[j])],
                       perche2=[f"il prezzo rompe il minimo dell'intervallo d'apertura {nome} ({ora}, {_NOME_TF[tf]}) a "
                                f"{_p(y)}: vendo, stop sul massimo dell'intervallo {_p(x)}, niente obiettivo"
                                for x, y in zip(h[j], l[j])])
    R = Regole(uno_per_gruppo=True, testi=_testi("stop all'altro estremo dell'intervallo d'apertura",
                                                    "obiettivo raggiunto", "chiusura delle 16:00 di New York"))
    return I, R


def orb_new_york(M, tf, var):
    return _orb(M, tf, var, 9 * 60 + 30, "di New York")


def orb_comex(M, tf, var):
    return _orb(M, tf, var, 8 * 60 + 20, "del COMEX")


# ============================================================================== S05 finestre ICT
def ict_finestre(M: Mercato, tf: int, var: str):
    B, C = M.B, M.candele(tf)
    giorni, dow = _giorni(B)
    giorni = giorni[dow < 5]
    lista = []
    for W in (7 * 60, 8 * 60, 9 * 60):
        TW0 = D.t_ny(giorni, W)
        TW1 = TW0 + 30 * MIN
        TF1 = TW0 + 90 * MIN
        a, b = B.i_da(TW0), B.i_da(TW1)
        pieni = (b - a) >= 15
        hi = _riduci(B.h, a, b, np.maximum)
        lo = _riduci(B.l, a, b, np.minimum)
        # candele del periodo del segnale [W+30, W+90)
        ia, ib = np.searchsorted(C.start, TW1, "left"), np.searchsorted(C.fine, TF1, "right")
        for gi in np.flatnonzero(pieni & (ib > ia)):
            js = np.arange(ia[gi], ib[gi])
            H, L, Cc = C.h[js], C.l[js], C.c[js]
            mx = np.maximum.accumulate(H)
            mn = np.minimum.accumulate(L)
            ph, pl = hi[gi], lo[gi]
            for kk in np.flatnonzero((H > ph) & (Cc < ph)):
                lista.append((C.fine[js[kk]], -1, mx[kk], pl, giorni[gi],
                              f"alle {_ore(W)}-{_ore(W + 30)} di New York la finestra fa massimo {_p(ph)}: la candela a "
                              f"{_NOME_TF[tf]} lo supera e richiude sotto (liquidità presa): vendo, stop sopra il "
                              f"massimo {_p(mx[kk])}, " + (f"obiettivo il minimo della finestra {_p(pl)}" if var == "V1" else "obiettivo 2R")))
            for kk in np.flatnonzero((L < pl) & (Cc > pl)):
                lista.append((C.fine[js[kk]], 1, mn[kk], ph, giorni[gi],
                              f"alle {_ore(W)}-{_ore(W + 30)} di New York la finestra fa minimo {_p(pl)}: la candela a "
                              f"{_NOME_TF[tf]} scende sotto e richiude sopra (liquidità presa): compro, stop sotto il "
                              f"minimo {_p(mn[kk])}, " + (f"obiettivo il massimo della finestra {_p(ph)}" if var == "V1" else "obiettivo 2R")))
    if not lista:
        return vuote(), Regole()
    t, lato, st, tg, g, pq = (np.asarray(x) if i < 5 else list(x) for i, x in enumerate(zip(*lista)))
    n = len(t)
    I = Intenzioni(t_att=t, lato=lato, tipo=np.zeros(n), stop_px=st, tgt_px=tg if var == "V1" else None,
                   tgt_minR=np.full(n, 1.0) if var == "V1" else None, tgt_R=np.full(n, 2.0),
                   t_usc=D.t_ny(g, 12 * 60), gruppo=g, perche=pq)
    R = Regole(uno_per_gruppo=True, testi=_testi("stop oltre l'estremo della spazzata", "obiettivo raggiunto",
                                                    "mezzogiorno di New York (solo mattina)"))
    return I, R


# ============================================================================== S06 banda di rumore
def banda_rumore(M: Mercato, tf: int, var: str):
    B, C = M.B, M.candele(tf)
    giorni, dow = _giorni(B)
    giorni = giorni[dow < 5]
    if var == "V3":
        T0 = D.t_londra(giorni, 8 * 60)
        chiave_min = C.lon_min
        nome_s = "da Londra (8:00)"
    else:
        T0 = D.t_ny(giorni, 9 * 60 + 30)
        chiave_min = C.ny_min
        nome_s = "di New York (9:30)"
    i0 = B.i_da(T0)
    buono = (i0 < B.n)
    buono[buono] &= (B.t[i0[buono]] - T0[buono]) < 5 * MIN
    apertura = pd.Series(np.where(buono, B.o[np.minimum(i0, B.n - 1)], np.nan), index=giorni)
    t0_g = pd.Series(T0, index=giorni)
    ap = apertura.reindex(C.giorno).to_numpy()
    t0c = t0_g.reindex(C.giorno).to_numpy()
    dopo = C.start >= np.where(np.isnan(t0c), np.inf, t0c)          # candele dalla apertura della sessione in poi
    mossa = np.where(dopo, np.abs(C.c / ap - 1), np.nan)
    tab = pd.DataFrame({"g": C.giorno, "k": chiave_min, "m": mossa}).dropna()
    tab = tab.pivot_table(index="g", columns="k", values="m", aggfunc="first")
    sigma_t = tab.shift(1).rolling(14, min_periods=14).mean()
    st_lookup = sigma_t.stack()
    sigma = st_lookup.reindex(pd.MultiIndex.from_arrays([C.giorno, chiave_min])).to_numpy()
    su, giu = ap * (1 + sigma), ap * (1 - sigma)
    o, h, l, c = C.o, C.h, C.l, C.c
    sma16 = D.sma(c, 16)
    sma_su = sma16 > np.r_[np.nan, sma16[:-1]]
    sma_giu = sma16 < np.r_[np.nan, sma16[:-1]]
    hh8, ll8 = D.massimo_prima(h, 8), D.minimo_prima(l, 8)
    dc = np.abs(np.diff(c, prepend=np.nan))
    er = np.abs(c - np.r_[np.full(20, np.nan), c[:-20]]) / pd.Series(dc).rolling(20).sum().to_numpy()
    a14 = D.atr(h, l, c, 14)
    if var == "V3":
        fin = (C.fine_lon_min >= 8 * 60 + 10) & (C.fine_ny_min <= 15 * 60) & (C.fine_ny_min >= 3 * 60)
    else:
        fin = (C.fine_ny_min >= 9 * 60 + 40) & (C.fine_ny_min <= 15 * 60)
    fin &= C.dow < 5
    lungo = fin & (c > sma16) & sma_su & (c > hh8) & (er > 0.40) & (c > su)
    corto = fin & (c < sma16) & sma_giu & (c < ll8) & (er > 0.40) & (c < giu)
    usc = D.t_ny(C.giorno, 15 * 60 + 55)
    lista = []
    for lato, m in ((1, lungo), (-1, corto)):
        j = np.flatnonzero(m & ~np.isnan(a14))
        if len(j) == 0:
            continue
        n = len(j)
        perche = [f"a {_NOME_TF[tf]} il prezzo esce dalla banda di rumore {'alta' if lato > 0 else 'bassa'} "
                  f"({_p(b_)}) della sessione {nome_s}, con media 16 che {'sale' if lato > 0 else 'scende'}, "
                  f"{'nuovo massimo' if lato > 0 else 'nuovo minimo'} di 8 candele ed efficiency ratio {str(round(e_, 2)).replace(".", ",")}: "
                  f"{'compro' if lato > 0 else 'vendo'}, stop a 2 ATR ({_p(2 * a_)} $)"
                  + (", stop che segue a 3,5 ATR" if var == "V2" else "")
                  for b_, e_, a_ in zip((su if lato > 0 else giu)[j], er[j], a14[j])]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_dist=2 * a14[j],
                                atr=a14[j], t_usc=usc[j], perche=perche))
    R = Regole(trail_atr=3.5 if var == "V2" else None,
               testi=_testi("stop iniziale a 2 ATR toccato", "obiettivo raggiunto",
                            "uscita delle 15:55 di New York" if var != "V3" else "uscita delle 15:55 di New York"))
    R.testi["stop_segue"] = "stop che segue a 3,5 ATR dal miglior prezzo toccato"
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


# ============================================================================== S12 VWAP + EMA 9
def vwap_ema9(M: Mercato, tf: int, var: str):
    B, C = M.B, M.candele(tf)
    if "vwap" not in M._cache:
        px = (B.o + B.h + B.l + B.c) / 4
        g = B.giorno
        num = pd.Series(px * B.v).groupby(g).cumsum().to_numpy()
        den = pd.Series(B.v).groupby(g).cumsum().to_numpy()
        M._cache["vwap"] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    vw = M._cache["vwap"][C.ultima]
    c = C.c
    e9 = D.ema(c, 9)
    a14 = D.atr(C.h, C.l, c, 14)
    e9p, vwp = np.r_[np.nan, e9[:-1]], np.r_[np.nan, vw[:-1]]
    su = (e9 > vw) & (e9p <= vwp)
    giu = (e9 < vw) & (e9p >= vwp)
    fin = (C.fine_lon_min >= 8 * 60) & (C.fine_ny_min <= 15 * 60) & (C.fine_ny_min >= 2 * 60) & (C.dow < 5)
    usc = D.t_ny(C.giorno, 16 * 60)
    lista = []
    for lato, m in ((1, su & fin), (-1, giu & fin)):
        j = np.flatnonzero(m & ~np.isnan(a14))
        if len(j) == 0:
            continue
        n = len(j)
        mult = 1.5 if var == "V1" else 1.0
        perche = [f"a {_NOME_TF[tf]} la EMA 9 incrocia {'sopra' if lato > 0 else 'sotto'} il VWAP del giorno ({_p(v)}): "
                  f"{'compro' if lato > 0 else 'vendo'}, stop a {str(mult).replace('.', ',')} ATR, "
                  + ("obiettivo 2R" if var == "V2" else "fuori all'incrocio opposto") for v in vw[j]]
        lista.append(Intenzioni(t_att=C.fine[j], lato=np.full(n, lato), tipo=np.zeros(n), stop_dist=mult * a14[j],
                                tgt_R=np.full(n, 2.0) if var == "V2" else None, t_usc=usc[j], perche=perche))
    R = Regole(testi=_testi("stop toccato", "obiettivo 2R raggiunto", "chiusura delle 16:00 di New York"))
    if var == "V1":
        R.uscite = {1: C.fine[giu], -1: C.fine[su]}
        R.testi["segnale"] = "la EMA 9 incrocia il VWAP nel verso opposto"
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


def oro_tenuto(M: Mercato, tf: int, var: str):
    C = M.candele(tf)
    t_es = pd.Timestamp("2024-01-01").value
    t = [int(C.start[0])]
    usc = [t_es]
    if C.start[-1] > t_es:
        t.append(int(C.start[np.searchsorted(C.start, t_es)]))
        usc.append(MAI)
    n = len(t)
    I = Intenzioni(t_att=np.asarray(t), lato=np.ones(n), tipo=np.zeros(n), t_usc=np.asarray(usc),
                   perche=["compro l'oro all'inizio del periodo e lo tengo (metro di paragone)"] * n)
    return I, Regole(esposizione=True, testi=_testi("", "", "fine del periodo (si riparte da capo nell'esame)"))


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


# ============================================================================== elenco
TUTTI_TF = [1, 5, 15, 60, 240, 1440]

STRATEGIE = [
    {"id": "ttfm", "nome": "TTFM (TTrades Fractal Model)", "f": ttfm, "tf": [1, 5, 15, 60], "var": ["V1", "V2", "V3"],
     "fonte": "TTrades TNybDCtwBnc; abbinamento 4h→15m da q3nauvjT3q0", "bp": True,
     "riga": "bias dalla candela di ieri, CISD nel punto d'interesse, stop sul minimo protetto, obiettivo 2R"},
    {"id": "volume_profile", "nome": "Livelli del volume profile (Syndicate Trading)", "f": volume_profile,
     "tf": [5, 15, 60, 240], "var": ["V1", "V2", "V3"], "fonte": "Syndicate Trading 3TQ-oZpvaxs", "bp": True,
     "riga": "chiusura sotto il POC di ieri → short; spazzata e rimbalzo dal POC → long; obiettivi del video o 2R"},
    {"id": "orb_new_york", "nome": "Apertura di New York (Zarattini-Aziz)", "f": orb_new_york, "tf": [1, 5, 15, 60],
     "var": ["V1", "V2", "V3"], "fonte": "Algovibes hrsyFccgOOE (Zarattini e Aziz 2023)", "bp": True,
     "solo_minuti": True, "riga": "verso della candela delle 9:30, stop all'altro estremo, 10R o chiusura alle 16"},
    {"id": "orb_comex", "nome": "Apertura del COMEX (Zarattini-Aziz alle 8:20)", "f": orb_comex, "tf": [1, 5, 15, 60],
     "var": ["V1", "V2", "V3"], "fonte": "sintesi del 27/11, proposta 5", "bp": True, "solo_minuti": True,
     "riga": "verso della candela delle 8:20, stop all'altro estremo, 10R o chiusura alle 16"},
    {"id": "ict_finestre", "nome": "Finestre ICT delle 7, 8 e 9 di New York", "f": ict_finestre, "tf": [1, 5, 15],
     "var": ["V1", "V2"], "fonte": "ICT GKeLVR3dPuI", "bp": True,
     "riga": "spazzata del massimo/minimo della mezz'ora e rientro → verso l'altro lato; una al giorno, fuori alle 12"},
    {"id": "banda_rumore", "nome": "Banda di rumore (Algovibes, tema 17)", "f": banda_rumore, "tf": [1, 5, 15],
     "var": ["V1", "V2", "V3"], "fonte": "Algovibes vP9YNnrftiA (Zarattini, Aziz e Barbon 2024)", "bp": True,
     "riga": "uscita dalla banda di rumore con media, massimi ed efficiency ratio d'accordo; stop 2 ATR; fuori alle 15:55"},
    {"id": "struttura", "nome": "Struttura con massimi e minimi crescenti (@tradesbysci)", "f": struttura,
     "tf": TUTTI_TF, "var": ["V1", "V2", "V3"], "fonte": "reel DfnFvTKKw_K", "bp": True,
     "riga": "massimi e minimi crescenti e rottura dell'ultimo massimo → long (specchio short); stop sull'ultimo swing"},
    {"id": "donchian", "nome": "Canale di Donchian 20 + EMA 200 (TradeIQ)", "f": donchian, "tf": TUTTI_TF,
     "var": ["V1", "V2"], "fonte": "TradeIQ tSTd_kvNFGw; nome «Donchian Channel Scalper» DewydSUIACH", "bp": True,
     "riga": "chiusura oltre il canale di 20 candele nel verso della EMA 200; stop 1,5 ATR"},
    {"id": "candele_atr", "nome": "Candele ATR (rottura di volatilità, weekend flat)", "f": candele_atr, "tf": TUTTI_TF,
     "var": ["V1", "V2"], "fonte": "nome dal reel DgKTEFaR3RZ, regola fissata qui", "bp": True,
     "riga": "candela che si allontana di oltre k ATR dalla chiusura prima; stop 1 ATR, 2R, fuori dopo 20 candele"},
    {"id": "tartarughe", "nome": "Tartarughe 20/10 (Turtle)", "f": tartarughe, "tf": TUTTI_TF, "var": ["V1", "V2"],
     "fonte": "H_w4c63UF2c", "bp": True,
     "riga": "rottura del massimo di 20 candele, stop 2 ATR e stop che segue sul minimo di 10"},
    {"id": "ema_incrocio", "nome": "Incrocio EMA 9/21 con EMA 200 (TradeIQ)", "f": ema_incrocio, "tf": TUTTI_TF,
     "var": ["V1", "V2"], "fonte": "TradeIQ tSTd_kvNFGw", "bp": True,
     "riga": "EMA 9 incrocia la EMA 21 nel verso della EMA 200; stop 1,5 ATR"},
    {"id": "vwap_ema9", "nome": "VWAP + EMA 9", "f": vwap_ema9, "tf": [1, 3, 5, 15], "var": ["V1", "V2"],
     "fonte": "reel DgggGZct2PC", "bp": True,
     "riga": "EMA 9 incrocia il VWAP del giorno, dalle 8 di Londra alle 15 di New York"},
    {"id": "salto_lunedi", "nome": "Salto del lunedì (chiusura del gap)", "f": salto_lunedi, "tf": [5, 60],
     "var": ["V1", "V2"], "fonte": "R6 della sintesi del 6/12 (5zJIWf5EzPI), adattata all'oro", "bp": False,
     "riga": "salto della riapertura oltre k ATR → si scommette che si richiuda entro il lunedì"},
    {"id": "fascia_asiatica", "nome": "Rottura della fascia asiatica (Photon Trading)", "f": fascia_asiatica,
     "tf": [1, 5, 15, 60], "var": ["V1", "V2"], "fonte": "Photon Trading 2ZnKaihQoVo", "bp": True,
     "riga": "chiusura oltre la fascia 2-8 di Londra fra le 8 e le 12; una al giorno"},
    {"id": "fattori_oro", "nome": "Fattori dell'oro: tassi reali o dollaro (@maleighfreestone)", "f": fattori_oro,
     "tf": [1440], "var": ["V1", "V2"], "fonte": "reel DcamiNQojZT e DdViV_PIM3o", "bp": False, "esposizione": True,
     "riga": "oro tenuto quando il tasso reale (V1) o il dollaro (V2) è sotto la media di 100 giorni"},
    {"id": "oro_tenuto", "nome": "Oro comprato e tenuto (non dai video)", "f": oro_tenuto, "tf": [1440], "var": ["V1"],
     "fonte": "classica, metro di paragone", "bp": False, "esposizione": True, "riga": "si compra e si tiene"},
    {"id": "media_200", "nome": "Media di 200 giorni (non dai video)", "f": media_200, "tf": [1440], "var": ["V1"],
     "fonte": "classica", "bp": False, "esposizione": True, "riga": "oro tenuto sopra la media di 200 giorni"},
    {"id": "notte_asiatica", "nome": "Notte asiatica (non dai video)", "f": notte_asiatica, "tf": [60], "var": ["V1"],
     "fonte": "classica", "bp": False, "esposizione": True, "riga": "long dalle 18:00 alle 2:00 di New York"},
]
PER_ID = {s["id"]: s for s in STRATEGIE}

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


def descrizione(sid: str, var: str) -> str:
    base = "V1" if var == "V1+BP" else var
    t = VARIANTI.get(sid, {}).get(base, base)
    return t + (" + filtri di Biz Pov" if var == "V1+BP" else "")


# ============================================================================== uso dal vivo (gara)
def posizione_attuale(df: pd.DataFrame, passo_min: int, sid: str, tf: int, variante: str) -> dict:
    """Per la gara: dato lo storico della base fino all'ultima candela CHIUSA (indice in UTC, colonne
    open/high/low/close/volume), dice se la strategia ha una posizione aperta adesso e con quali livelli.
    Rifà le operazioni sullo storico con lo stesso motore della prova: l'ultima operazione ancora aperta a fine
    dati è la posizione di adesso. Restituisce {'lato': +1/−1/0, 'entrata', 'stop', 'obiettivo', 'perche', ...}."""
    import motore as Mo
    B = D.Base(df, passo_min, "dal vivo")
    s = PER_ID[sid]
    vb = "V1" if variante == "V1+BP" else variante
    I, R = s["f"](Mercato(B), tf, vb)
    R.bp = variante == "V1+BP"
    T = Mo.esegui(B, I, R)
    if T.empty or T["uscita"].iloc[-1] != "fine dati":
        return {"lato": 0, "perche": "nessuna posizione aperta"}
    r = T.iloc[-1]
    return {"lato": int(r["lato"]), "entrata_utc": str(pd.Timestamp(int(r["t_in"]))), "entrata": float(r["px_in"]),
            "stop": None if np.isnan(r["stop"]) else float(r["stop"]),
            "obiettivo": None if np.isnan(r["obiettivo"]) else float(r["obiettivo"]),
            "perche": r["perche"].split(". USCITA:")[0]}
