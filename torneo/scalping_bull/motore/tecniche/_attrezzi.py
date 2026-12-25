# -*- coding: utf-8 -*-
"""Pezzi comuni ai riconoscitori."""
import numpy as np

from nucleo import LONG, Grafico


def corsa(x):
    """Quante candele di fila, fino a questa compresa, rispettano la condizione."""
    n = np.arange(1, len(x) + 1)
    return n - np.maximum.accumulate(np.where(x, 0, n))


def ultimi(x, n, f):
    """f (np.max, np.min, np.mean) sulle ultime n candele, questa compresa."""
    from numpy.lib.stride_tricks import sliding_window_view as w
    x = np.asarray(x, float)
    return np.concatenate([np.full(n - 1, np.nan), f(w(x, n), 1)]) if len(x) >= n else np.full(len(x), np.nan)


def visto(g, lato):
    """Il grafico visto dal lato dell'operazione: per lo short si capovolge (1/prezzo), cosi' ogni regola si scrive una volta sola, al rialzo.
    Restituisce h, l, c, o, media(n) e la funzione che riporta un prezzo alla scala vera."""
    if lato == LONG:
        return g.h, g.l, g.c, g.o, g.ema, float
    return 1 / g.l, 1 / g.h, 1 / g.c, 1 / g.o, lambda n: 1 / g.ema(n), lambda x: float(1 / x)


def bud(g, **p):
    """I Bud di bud.py (candela che rompe la EMA 10 + riposo), calcolati una volta sola per grafico e parametri."""
    chiave = ("bud", tuple(sorted(p.items())))
    if chiave not in g._memo:
        import importlib.util
        from pathlib import Path
        s = importlib.util.spec_from_file_location("figura_bud", Path(__file__).with_name("bud.py"))
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        g._memo[chiave] = m.cerca(g, p)
    return g._memo[chiave]


def prima_media(medie, i, livello, minimo=0.1):
    """Nel grafico «visto»: la media piu' vicina sopra il livello di almeno `minimo` %, oppure None."""
    sopra = [float(m[i]) for m in medie if (m[i] / livello - 1) * 100 > minimo]
    return min(sopra) if sopra else None


def cime(x, m):
    """I massimi relativi: candele piu' alte delle m prima e delle m dopo (quindi si conoscono solo m candele piu' tardi)."""
    from numpy.lib.stride_tricks import sliding_window_view as w
    if len(x) < 2 * m + 1:
        return np.array([], int)
    f = w(np.asarray(x, float), 2 * m + 1)
    return np.flatnonzero((f[:, m] == f.max(1)) & (f[:, m] > f[:, m - 1]) & (f[:, m] > f[:, m + 1])) + m
