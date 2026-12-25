# -*- coding: utf-8 -*-
"""Gli occhi del bot: tutto quello che guarda prima di decidere, candela per candela, usando solo candele gia' chiuse.

`guarda(g, alti, btc, posto)` restituisce {nome: array lungo quanto il grafico}. Serve uguale alla prova sul passato e dal vivo.
Tre famiglie: VERSO (il segno conta: per lo short si gira), NEUTRE, e la coppia sopra/sotto degli ostacoli (per lo short si scambia).
Da dove vengono: Bitcoin come indice (15HagByBr_E), EMA in testa (v1Xyss3rKB4), grafico pulito (v1Xyss3rKB4), numero di candele stanche (DGCx0HJmND8).
"""
import numpy as np

from nucleo import GIORNO
from tecniche._attrezzi import ultimi

ORA = 3_600_000
VERSO = ["d5", "d10", "d60", "d223", "p10", "p60", "alto10", "alto60", "alto223", "giorno5", "giorno10", "giorno60", "r1", "r4", "r24",
         "b1", "b4", "b24", "btc10", "btc60", "forza1", "forza4", "tira", "spinta"]
NEUTRE = ["atr", "atr_rel", "ordine", "incroci10", "incroci60", "ombre", "volume", "scambi", "posto", "var24", "ore_in_lista", "ora", "feriale", "nasdaq", "eta"]


def ultima_chiusa(alto, fine):
    """Indice dell'ultima candela del grafico piu' alto gia' chiusa all'istante `fine` (-1 se manca)."""
    return np.searchsorted(alto.t + alto.passo, fine, side="right") - 1


def a_quel_tempo(alto, valori, fine):
    i = ultima_chiusa(alto, fine)
    return np.where(i >= 0, np.asarray(valori, float)[np.maximum(i, 0)], np.nan)


def ritorno(g, minuti):
    n = max(1, minuti // g.minuti)
    r = np.full(g.n, np.nan)
    if g.n > n:
        r[n:] = (g.c[n:] / g.c[:-n] - 1) * 100
    return r


def conta(x, n):
    """Quante volte vero nelle ultime n candele, questa compresa (meno, all'inizio)."""
    s = np.cumsum(np.asarray(x, float))
    return s - np.concatenate([np.zeros(min(n, len(s))), s[:-n]]) if len(s) > n else s


def guarda(g, alti, btc, posto):
    """g: grafico della figura (5m o 30m). alti: {"30m":…, "4h":…, "1d":…}. btc: Bitcoin a 5 minuti.
    posto: {"posto", "var24", "scambi", "ore"} gia' allineati alle candele di g (chi e' in lista e da quanto)."""
    c, fine, atr = g.c, g.t + g.passo, np.maximum(g.atr / g.c * 100, 1e-6)
    f = {"atr": atr}
    for n in (5, 10, 60, 223):
        f[f"d{n}"] = (c / g.ema(n) - 1) * 100 / atr
    for n, k in ((10, 3), (60, 12)):
        e = g.ema(n)
        p = np.zeros(g.n)
        p[k:] = (e[k:] / e[:-k] - 1) * 100
        f[f"p{n}"] = p / atr
    lungo = ultimi(g.ampiezza / g.c * 100, 100, np.mean)
    f["atr_rel"] = atr / np.where(np.isnan(lungo) | (lungo <= 0), atr, lungo)
    # grafico pulito o sporco: quante volte le chiusure attraversano le medie, quanta strada utile, quante ombre
    for n in (10, 60):
        sopra = c > g.ema(n)
        f[f"incroci{n}"] = conta(np.concatenate([[False], sopra[1:] != sopra[:-1]]), 48)
    k = 48
    strada = conta(np.abs(np.diff(c, prepend=c[0])), k)
    netto = np.concatenate([np.zeros(min(k, g.n)), c[k:] - c[:-k]])[:g.n]
    f["tira"] = np.divide(netto, strada, out=np.zeros(g.n), where=strada > 0)
    f["ordine"] = np.abs(f["tira"])
    amp = np.maximum(g.ampiezza, 1e-12)
    f["ombre"] = conta(1 - g.corpo / amp, 24) / np.minimum(np.arange(1, g.n + 1), 24)
    f["spinta"] = conta((g.c - g.o) / amp, 3) / 3
    media = conta(g.q, 20) / np.minimum(np.arange(1, g.n + 1), 20)
    f["volume"] = np.log(np.maximum(g.q, 1) / np.maximum(media, 1))
    # i time frame piu' alti: dove sta il prezzo rispetto alle loro medie, e il primo ostacolo sopra e sotto
    su, giu = np.full(g.n, np.inf), np.full(g.n, np.inf)
    livelli = [g.ema(60), g.ema(223)]
    alto = alti["4h" if g.tf == "30m" else "30m"]
    for n in (10, 60, 223):
        m = a_quel_tempo(alto, alto.ema(n), fine)
        f[f"alto{n}"] = (c / m - 1) * 100 / atr
        livelli.append(m)
    d = alti["1d"]
    quanti = ultima_chiusa(d, fine)
    for n in (5, 10, 60):
        m = a_quel_tempo(d, d.ema(n), fine)
        m[quanti < n // 2] = np.nan                          # moneta troppo giovane: la media giornaliera non dice niente
        f[f"giorno{n}"] = (c / m - 1) * 100 / atr
        livelli.append(m)
    f["eta"] = quanti.astype(float)
    for m in livelli:
        x = (m / c - 1) * 100
        su = np.where(x > 0.05, np.fmin(su, x), su)
        giu = np.where(x < -0.05, np.fmin(giu, -x), giu)
    f["sopra"], f["sotto"] = np.minimum(su, 50) / atr, np.minimum(giu, 50) / atr
    # la moneta e Bitcoin
    for ore in (1, 4, 24):
        f[f"r{ore}"] = ritorno(g, ore * 60)
        f[f"b{ore}"] = a_quel_tempo(btc, ritorno(btc, ore * 60), fine)
    f["forza1"], f["forza4"] = f["r1"] - f["b1"], f["r4"] - f["b4"]
    b30, _ = btc.superiore("30m")
    batr = b30.atr / b30.c * 100
    for n in (10, 60):
        f[f"btc{n}"] = a_quel_tempo(b30, (b30.c / b30.ema(n) - 1) * 100 / batr, fine)
    # classifica e orologio
    f["posto"], f["var24"], f["scambi"], f["ore_in_lista"] = posto["posto"], posto["var24"], np.log10(np.maximum(posto["scambi"], 1)), posto["ore"]
    minuto = (fine // 60_000) % 1440
    f["ora"] = minuto / 60
    giorno = (fine // GIORNO + 4) % 7                        # 0 = domenica
    f["feriale"] = ((giorno >= 1) & (giorno <= 5)).astype(float)
    # apertura del Nasdaq, 9:30 di New York: 14:30 UTC d'inverno, 13:30 con l'ora legale; lui sta fermo un'ora
    apre = np.where(ora_legale_usa(fine), 13.5, 14.5)
    f["nasdaq"] = ((f["feriale"] > 0) & (f["ora"] >= apre - 0.01) & (f["ora"] < apre + 1)).astype(float)
    return f


def ora_legale_usa(ms):
    """Dalla seconda domenica di marzo alla prima di novembre."""
    ms = np.asarray(ms, np.int64)
    anni = ms.astype("datetime64[ms]").astype("datetime64[Y]")
    marzo = (anni + np.timedelta64(2, "M")).astype("datetime64[D]")
    novembre = (anni + np.timedelta64(10, "M")).astype("datetime64[D]")
    dom = lambda x: (7 - (x.astype(int) + 4) % 7) % 7        # giorni che mancano alla prima domenica
    da = marzo + (dom(marzo) + 7).astype("timedelta64[D]")
    a = novembre + dom(novembre).astype("timedelta64[D]")
    g = ms.astype("datetime64[ms]").astype("datetime64[D]")
    return (g >= da) & (g < a)


def dal_lato(f, j, lato):
    """La fotografia alla candela j, vista da chi vuole comprare (1) o vendere allo scoperto (-1)."""
    x = {k: float(f[k][j]) * lato for k in VERSO}
    x.update({k: float(f[k][j]) for k in NEUTRE})
    x["spazio"], x["appoggio"] = (float(f["sopra"][j]), float(f["sotto"][j])) if lato > 0 else (float(f["sotto"][j]), float(f["sopra"][j]))
    return x
