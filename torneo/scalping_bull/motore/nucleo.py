# -*- coding: utf-8 -*-
"""Base comune del riconoscitore: candele con le medie, segnali e prova sul passato con i costi.

Serve sia alla prova sullo storico sia agli avvisi dal vivo: una tecnica si scrive una volta sola,
in `bot/tecniche/SLUG.py`, come funzione `cerca(g, p) -> list[Segnale]`.

Regola che non si rompe mai: un segnale con `i = 100` può usare SOLO le candele fino alla 100 compresa
(già chiuse). Tutto ciò che viene dopo è il futuro.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

MINUTI = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
GIORNO = 86_400_000
LONG, SHORT = 1, -1


# ------------------------------------------------------------------ candele

def media_esponenziale(x, n):
    """EMA classica (alfa = 2/(n+1)), prima candela come punto di partenza."""
    a = 2.0 / (n + 1)
    try:
        from scipy.signal import lfilter
        y, _ = lfilter([a], [1, a - 1], x, zi=[(1 - a) * x[0]])
        return y
    except ImportError:
        y = np.empty(len(x))
        m = float(x[0])
        for k, v in enumerate(x):
            m += a * (float(v) - m)
            y[k] = m
        return y


class Grafico:
    """Candele di una moneta su un time frame, con tutto ciò che serve a riconoscere le figure.

    Array: t (apertura, ms UTC), o, h, l, c, v (moneta), q (controvalore USDT).
    `ema(n)` dà la media; le sue sono 5, 10, 60, 223 (cripto) e 50, 200 altrove.
    """

    def __init__(self, moneta, tf, d):
        self.moneta, self.tf, self.minuti = moneta, tf, MINUTI[tf]
        self.passo = self.minuti * 60_000
        self.t = np.asarray(d["t"], dtype=np.int64)
        for k in "ohlc":
            setattr(self, k, np.asarray(d[k], dtype=float))
        self.v = np.asarray(d["v"], dtype=float) if "v" in d else np.zeros(len(self.t))
        self.q = np.asarray(d["q"], dtype=float) if "q" in d else self.v * self.c
        self.n = len(self.t)
        self._ema, self._memo = {}, {}

    def ema(self, n):
        if n not in self._ema:
            self._ema[n] = media_esponenziale(self.c, n)
        return self._ema[n]

    def _tieni(self, nome, f):
        if nome not in self._memo:
            self._memo[nome] = f()
        return self._memo[nome]

    # misure delle candele
    @property
    def verde(self):
        return self._tieni("verde", lambda: self.c > self.o)

    @property
    def corpo(self):
        return self._tieni("corpo", lambda: np.abs(self.c - self.o))

    @property
    def ampiezza(self):
        return self._tieni("ampiezza", lambda: self.h - self.l)

    @property
    def ombra_su(self):
        return self._tieni("ombra_su", lambda: self.h - np.maximum(self.o, self.c))

    @property
    def ombra_giu(self):
        return self._tieni("ombra_giu", lambda: np.minimum(self.o, self.c) - self.l)

    @property
    def atr(self):
        """Ampiezza media delle ultime 14 candele: dice quanto è «grande» una candela per quella moneta."""
        def f():
            pc = np.concatenate([[self.o[0]], self.c[:-1]])
            tr = np.maximum(self.h, pc) - np.minimum(self.l, pc)
            return media_esponenziale(tr, 27)          # come la media di Wilder a 14
        return self._tieni("atr", f)

    # il giorno: per lui la candela daily parte a mezzanotte UTC (1:00 italiana d'inverno, 2:00 d'estate)
    @property
    def giorno(self):
        return self._tieni("giorno", lambda: self.t // GIORNO)

    def _di_giornata(self):
        """Apertura del giorno, massimo e minimo del giorno fino alla candela PRIMA, e quelli di ieri."""
        def f():
            n = self.n
            ap, mx, mn = np.empty(n), np.full(n, np.nan), np.full(n, np.nan)
            mxi, mni, cie = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
            g = self.giorno
            inizi = np.flatnonzero(np.concatenate([[True], g[1:] != g[:-1]]))
            fini = np.concatenate([inizi[1:], [n]])
            for k, (a, b) in enumerate(zip(inizi, fini)):
                ap[a:b] = self.o[a]
                if b - a > 1:
                    mx[a + 1:b] = np.maximum.accumulate(self.h[a:b - 1])
                    mn[a + 1:b] = np.minimum.accumulate(self.l[a:b - 1])
                if k:
                    x, y = inizi[k - 1], fini[k - 1]
                    mxi[a:b], mni[a:b], cie[a:b] = self.h[x:y].max(), self.l[x:y].min(), self.c[y - 1]
            return {"apertura": ap, "max": mx, "min": mn, "max_ieri": mxi, "min_ieri": mni, "chiusura_ieri": cie}
        return self._tieni("giornata", f)

    apertura_giorno = property(lambda s: s._di_giornata()["apertura"])   # la sua linea del «cambio colore daily»
    max_giorno = property(lambda s: s._di_giornata()["max"])             # senza la candela in corso
    min_giorno = property(lambda s: s._di_giornata()["min"])
    max_ieri = property(lambda s: s._di_giornata()["max_ieri"])
    min_ieri = property(lambda s: s._di_giornata()["min_ieri"])

    # time frame più alti
    def superiore(self, tf):
        """(grafico più alto, indice) dove indice[i] = ultima candela più alta GIÀ CHIUSA alla fine della candela i (-1 se manca)."""
        def f():
            passo = MINUTI[tf] * 60_000
            chiave = self.t // passo
            inizi = np.flatnonzero(np.concatenate([[True], chiave[1:] != chiave[:-1]]))
            fini = np.concatenate([inizi[1:], [self.n]])
            d = {"t": chiave[inizi] * passo, "o": self.o[inizi], "c": self.c[fini - 1],
                 "h": np.maximum.reduceat(self.h, inizi), "l": np.minimum.reduceat(self.l, inizi),
                 "v": np.add.reduceat(self.v, inizi), "q": np.add.reduceat(self.q, inizi)}
            alto = Grafico(self.moneta, tf, d)
            fine = self.t + self.passo                       # istante in cui chiude la candela i
            idx = np.searchsorted(alto.t + alto.passo, fine, side="right") - 1
            return alto, idx
        return self._tieni("sup_" + tf, f)

    def taglia(self, a, b):
        """Una finestra di candele (per disegnare un esempio)."""
        a, b = max(0, a), min(self.n, b)
        return {k: getattr(self, k)[a:b] for k in ("t", "o", "h", "l", "c", "v", "q")}


# ------------------------------------------------------------------ segnali

@dataclass
class Segnale:
    tecnica: str
    lato: int                       # LONG o SHORT
    i: int                          # candela alla cui chiusura il segnale è pronto
    livello: float                  # prezzo d'ingresso
    ordine: str = "stop"            # stop = entra se il prezzo supera il livello; limite = se ci torna; mercato = subito
    valido: int = 3                 # quante candele resta valido l'ordine
    annulla: float = float("nan")   # se prima dell'ingresso il prezzo arriva qui, si lascia perdere
    annulla_chiusura: float = float("nan")  # idem, ma solo se una candela CHIUDE oltre questo prezzo
    arrivo_max: float = float("nan")  # «dritto per dritto»: niente ingresso se la candela che arriva al livello è partita più lontano di così (in %)
    stop: float = float("nan")      # uscita in perdita, appena il prezzo lo tocca
    rientro: float = float("nan")   # si esce se una candela CHIUDE di nuovo oltre questo prezzo (il suo modo più tipico)
    bersaglio: float = float("nan")
    verso: int = 0                  # l'obiettivo e' una media che si muove (60, 223): vale il suo ultimo valore gia' noto
    pareggio: float = float("nan")  # quando il prezzo tocca questo punto, lo stop va al prezzo d'ingresso
    segui: int = 0                  # media da seguire: si esce alla chiusura dall'altra parte (5, 10, 60, 223)
    poi_segui: int = 0              # dopo una chiusura oltre questa media, si segue lei al posto dell'altra
    max_candele: int = 0            # durata massima, 0 = nessuna
    incrocio: bool = False          # si esce quando la EMA 60 e la EMA 223 si incrociano (per esempio dopo uno Shimano)
    voto: float = 0.0               # quante condizioni favorevoli si sommano
    forma: dict = field(default_factory=dict)   # punti utili al disegno: {"livello": …, "prima": i, "tocchi": [i, i]}

    def come_dizionario(self):
        return asdict(self)


@dataclass
class Costi:
    """Percentuali per ogni lato dell'operazione. Bybit, utente normale: 0,055% a mercato, 0,02% con ordine limite."""
    mercato: float = 0.055
    limite: float = 0.020
    scivolo: float = 0.03           # quanto si perde in media fra il prezzo voluto e quello ottenuto


def simula(g: Grafico, s: Segnale, costi=Costi(), aperte=False, stanca=None):
    """Segue un segnale candela per candela. Restituisce l'operazione (dizionario) oppure None se non entra.
    Con `aperte` anche un'operazione non ancora finita torna indietro, col motivo «aperta» (serve dal vivo).
    `stanca` (vero/falso per candela): se si e' in guadagno e la candela e' stanca, si esce alla sua chiusura.

    Scelte prudenti: se nella stessa candela ci sono stop e bersaglio, conta lo stop; il bersaglio è preso solo
    se il prezzo lo supera davvero; nella candela d'ingresso si usa il percorso apertura→estremo vicino→estremo
    lontano→chiusura.
    """
    L, o, h, l, c = s.lato, g.o, g.h, g.l, g.c
    isnan = np.isnan
    k0 = None
    for k in range(s.i + 1, min(s.i + 1 + s.valido, g.n)):
        if s.ordine == "mercato":
            k0, prezzo, tipo = k, o[k], "mercato"
            break
        if not isnan(s.annulla_chiusura) and k > s.i + 1 and (c[k - 1] - s.annulla_chiusura) * (s.livello - s.annulla_chiusura) < 0:
            return None
        tocca = (h[k] >= s.livello) if (L == LONG) == (s.ordine == "stop") else (l[k] <= s.livello)
        if not isnan(s.annulla):
            rotto = l[k] <= s.annulla if s.annulla < s.livello else h[k] >= s.annulla
            if rotto and not tocca:
                return None
            if rotto and tocca and abs(o[k] - s.annulla) < abs(o[k] - s.livello):
                return None
        if tocca:
            if abs(s.livello / o[k] - 1) * 100 > s.arrivo_max:       # con arrivo_max assente (nan) il confronto è falso
                return None
            if s.ordine == "stop":
                prezzo, tipo = (max(o[k], s.livello) if L == LONG else min(o[k], s.livello)), "mercato"
            else:
                prezzo, tipo = (min(o[k], s.livello) if L == LONG else max(o[k], s.livello)), "limite"
            k0 = k
            break
    if k0 is None:
        return None
    prezzo0 = prezzo                                           # senza scivolo: serve a rifare i conti con altri costi e con la leva
    if tipo == "mercato":
        prezzo *= 1 + L * costi.scivolo / 100
    commissioni = costi.mercato if tipo == "mercato" else costi.limite
    stop, media = s.stop, (g.ema(s.segui) if s.segui else None)
    divario = g.ema(60) - g.ema(223) if s.incrocio else None
    migliore = peggiore = 0.0
    fine = g.n if not s.max_candele else min(g.n, k0 + s.max_candele)
    esito = None
    for k in range(k0, fine):
        basso, alto = l[k], h[k]
        if k == k0 and s.ordine != "mercato":
            # che cosa è successo dopo l'ingresso, dentro la stessa candela
            prima_alto = (h[k] - o[k]) < (o[k] - l[k])
            if s.ordine == "stop":
                if L == LONG and not prima_alto:
                    basso = min(prezzo, c[k])
                if L == SHORT and prima_alto:
                    alto = max(prezzo, c[k])
            else:
                if L == LONG and prima_alto:
                    alto = max(prezzo, c[k])
                if L == SHORT and not prima_alto:
                    basso = min(prezzo, c[k])
        sfavore, favore = (basso, alto) if L == LONG else (alto, basso)
        if not isnan(stop) and (sfavore - stop) * L <= 0:
            p = stop if k == k0 else (min(o[k], stop) if L == LONG else max(o[k], stop))
            esito = (k, p, "stop" if abs(stop - prezzo) > 1e-12 else "pareggio", "mercato")
            peggiore = min(peggiore, (p / prezzo0 - 1) * L * 100)
            break
        peggiore = min(peggiore, (sfavore / prezzo0 - 1) * L * 100)
        b = g.ema(s.verso)[k - 1] if s.verso else s.bersaglio
        if s.verso and (b - prezzo) * L <= 0:            # la media e' gia' stata raggiunta o superata: non fa piu' da obiettivo
            b = float("nan")
        if not isnan(b) and (favore - b) * L > 0:
            p = b if k == k0 else (max(o[k], b) if L == LONG else min(o[k], b))
            esito = (k, p, "bersaglio", "limite")
            break
        migliore = max(migliore, (favore / prezzo - 1) * L * 100)
        if not isnan(s.pareggio) and (favore - s.pareggio) * L >= 0:
            stop = prezzo if isnan(stop) else (max(stop, prezzo) if L == LONG else min(stop, prezzo))
        if not isnan(s.rientro) and (c[k] - s.rientro) * L < 0:
            esito = (k, c[k], "rientro", "mercato")
            break
        if s.poi_segui and (c[k] - g.ema(s.poi_segui)[k]) * L > 0:
            media = g.ema(s.poi_segui)
        if media is not None and (c[k] - media[k]) * L < 0:
            esito = (k, c[k], "chiusura oltre la media", "mercato")
            break
        if stanca is not None and stanca[k] and (c[k] - prezzo) * L > 0:
            esito = (k, c[k], "candela stanca", "mercato")
            break
        if divario is not None and divario[k] * divario[s.i] <= 0:
            esito = (k, c[k], "incrocio delle medie", "mercato")
            break
    if esito is None:
        sospesa = fine == g.n and (not s.max_candele or k0 + s.max_candele > g.n)
        if sospesa and not aperte:
            return None                                     # lo storico finisce con l'operazione ancora aperta
        esito = (fine - 1, c[fine - 1], "aperta" if sospesa else "tempo", "mercato")
    k1, uscita, motivo, tipo_u = esito
    uscita0 = uscita
    if tipo_u == "mercato":
        uscita *= 1 - L * costi.scivolo / 100
    commissioni += costi.mercato if tipo_u == "mercato" else costi.limite
    lordo = (uscita / prezzo - 1) * L * 100
    return {"moneta": g.moneta, "tf": g.tf, "tecnica": s.tecnica, "lato": L, "i": s.i, "entra": k0, "esce": k1,
            "t": int(g.t[k0]), "prezzo": float(prezzo), "uscita": float(uscita), "motivo": motivo,
            "netto": float(lordo - commissioni), "lordo": float(lordo), "candele": int(k1 - k0 + 1),
            "massimo_favore": float(migliore), "voto": float(s.voto), "massimo_contro": float(peggiore),
            "prezzo0": float(prezzo0), "uscita0": float(uscita0), "limite_entra": tipo == "limite", "limite_esce": tipo_u == "limite"}


def simula_tutti(g, segnali, costi=Costi()):
    """Una posizione alla volta per moneta e tecnica: i segnali che arrivano mentre si è dentro si saltano."""
    fuori, libero = [], -1
    for s in sorted(segnali, key=lambda x: x.i):
        if s.i < libero:
            continue
        op = simula(g, s, costi)
        if op:
            fuori.append(op)
            libero = op["esce"]
    return fuori


def sposta(g, s, salto):
    """Lo stesso segnale messo in un altro momento, con le stesse distanze in percentuale: è il paragone col caso."""
    j = s.i + salto
    if not 300 <= j < g.n - 5:
        return None
    f = g.c[j] / g.c[s.i]
    d = {k: getattr(s, k) * f for k in ("livello", "annulla", "annulla_chiusura", "stop", "rientro", "bersaglio", "pareggio")}
    return Segnale(s.tecnica, s.lato, j, ordine=s.ordine, valido=s.valido, segui=s.segui, arrivo_max=s.arrivo_max, incrocio=s.incrocio, poi_segui=s.poi_segui, verso=s.verso,
                   max_candele=s.max_candele, voto=s.voto, **d)


def ancora_valido(g, s):
    """Dal vivo: l'ordine è ancora in attesa alla fine dell'ultima candela chiusa? (né scattato, né annullato, né scaduto)"""
    k = np.arange(s.i + 1, g.n)
    if len(k) >= s.valido:
        return False
    if s.ordine == "mercato":
        return len(k) == 0
    su = (s.lato == LONG) == (s.ordine == "stop")
    if (g.h[k] >= s.livello).any() if su else (g.l[k] <= s.livello).any():
        return False
    if s.annulla == s.annulla and ((g.l[k] <= s.annulla).any() if s.annulla < s.livello else (g.h[k] >= s.annulla).any()):
        return False
    x = s.annulla_chiusura
    return not (x == x and ((g.c[k] - x) * (s.livello - x) < 0).any())


# ------------------------------------------------------------------ conti

def riassunto(operazioni, seme=7):
    """Numeri onesti di un gruppo di operazioni: tutto in percentuale del prezzo, senza leva, costi compresi."""
    if not operazioni:
        return {"operazioni": 0}
    x = np.array([o["netto"] for o in operazioni])
    lordo = np.array([o["lordo"] for o in operazioni])
    t = np.array([o["t"] for o in operazioni])
    ordine = np.argsort(t)
    curva = np.cumsum(x[ordine])
    vinte, perse = x[x > 0], x[x <= 0]
    # incertezza: si rimescolano le GIORNATE, non le singole operazioni (nello stesso giorno si somigliano)
    giorni = t // GIORNO
    u, inv = np.unique(giorni, return_inverse=True)
    somme, conte = np.bincount(inv, x), np.bincount(inv)
    r = np.random.default_rng(seme)
    k = r.integers(0, len(u), (2000, len(u)))
    medie = somme[k].sum(1) / conte[k].sum(1)
    return {
        "operazioni": int(len(x)), "giorni": int(len(u)),
        "vinte_pct": round(100 * len(vinte) / len(x), 1),
        "media_netta": round(float(x.mean()), 4), "media_lorda": round(float(lordo.mean()), 4),
        "mediana": round(float(np.median(x)), 4),
        "media_vinta": round(float(vinte.mean()), 3) if len(vinte) else None,
        "media_persa": round(float(perse.mean()), 3) if len(perse) else None,
        "guadagni_su_perdite": round(float(vinte.sum() / -perse.sum()), 3) if perse.sum() < 0 else None,
        "da": round(float(np.percentile(medie, 5)), 4), "a": round(float(np.percentile(medie, 95)), 4),
        "caduta_massima": round(float((np.maximum.accumulate(curva) - curva).max()), 2),
        "somma": round(float(x.sum()), 1),
        "candele_medie": round(float(np.mean([o["candele"] for o in operazioni])), 1),
    }
