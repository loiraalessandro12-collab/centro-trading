# -*- coding: utf-8 -*-
"""Il bot delle tecniche di Scalping The Bull nella gara, con SOLDI FINTI. Un giro: recupera le candele chiuse dall'ultima volta, decide, aggiorna i conti, scrive i file.

    python gara_bull.py                 un giro (la prima volta fissa la partenza)
    python gara_bull.py --cartella X    scrive in X invece che qui (per le prove)

Esce con 0 se va tutto bene (anche se la borsa non risponde: lo scrive negli avvisi e recupera al giro dopo), con 2 se un'operazione chiusa risulta cambiata.
Come lavora: LEGGIMI.md
"""
import argparse
import copy
import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
sys.path[:0] = [str(QUI), str(QUI / "motore")]
import conto as C  # noqa: E402
import motivi  # noqa: E402
import occasioni as O  # noqa: E402
from borsa import PASSO, ErroreBorsa, Okx  # noqa: E402
from nucleo import MINUTI, Grafico  # noqa: E402

CINQUE, ORA, GIORNO = 300_000, 3_600_000, 86_400_000
IN_BINANCE = 10e6                               # la lista: le monete che su Binance scambiano almeno 10 milioni al giorno, come nella prova
QUANTE, ETA = 7, 120                            # le prime sette per salita in 24 ore, piu' l'ultima; quotate da almeno 120 ore
STORIA = {"5m": 8, "30m": 21, "4h": 150, "1d": 900}   # giorni di candele prima della mezzanotte del giorno in cui si decide: cosi' il risultato non dipende da quando si lancia
VIE = {"rischio1": {}, "leva10": {"leva": 10}, "leva10_piena": {"leva": 10, "piena": True}}
VIE = {k + d: {**v, "volte": x} for k, v in VIE.items() for d, x in (("", 1.0), ("_doppi", 2.0))}       # ognuna anche con i costi doppi
NOMI = {"rischio1": "Bot Scalping The Bull, rischio 1%", "leva10": "Bot Scalping The Bull, leva 10 prudente", "leva10_piena": "Bot Scalping The Bull, leva 10 con tutto il conto"}
COME = {"rischio1": "Ogni operazione rischia l'1% del conto. ",
        "leva10": "Leva 10 prudente, come consiglia a chi inizia: a ogni operazione mette a garanzia solo il 10% del conto e muove dieci volte tanto. ",
        "leva10_piena": "Leva 10 con tutto il conto a garanzia, una operazione alla volta: è la versione più vicina a come opera lui. Se il prezzo va contro del 7% il conto è finito. "}
REGOLA = "Guarda le sette cripto salite di più e l'ultima in classifica, riconosce le figure a 5 e 30 minuti e prende solo le migliori due su cento secondo un modello. "
ESAME = {"rischio1": "Sul passato perde: all'esame su mesi mai guardati prima (gennaio 2023 – giugno 2025) 100 € sono diventati 12, dopo i costi. ",
         "leva10": "Sul passato perde: all'esame su mesi mai guardati prima (gennaio 2023 – giugno 2025) 100 € sono diventati 5 entro luglio 2023, e lì si è fermata. ",
         "leva10_piena": "Sul passato perde: all'esame su mesi mai guardati prima (gennaio 2023 – giugno 2025) il conto è finito alla prima operazione; partendo da ognuno dei 30 mesi ha perso 30 volte su 30. "}
VISTI = "Da luglio 2025 in poi i mesi erano già stati guardati: fino a marzo 2026 per scegliere la regola, da aprile 2026 con le figure una per una. Non valgono come esame."
ORIGINE = "Bot nostro, non del canale: tecniche spiegate nei video YouTube di Scalping The Bull, riscritte come regole e scelte da un modello"
COLONNE = ["id", "gruppo", "strategia", "timeframe", "variante", "entrata_utc", "entrata_roma", "uscita_utc", "uscita_roma", "lato", "prezzo_entrata", "stop", "obiettivo", "prezzo_uscita", "uscita",
           "pct_prima_costi", "pct_dopo_costi", "conto_pct_dopo_costi", "leva", "perche", "capitale_prima_eur", "risultato_eur", "capitale_dopo_eur",
           "mercato", "figura", "operazione", "valore_eur", "margine_eur", "costi_eur", "finanziamento_eur", "liquidata", "entrata_ms", "uscita_ms"]


# ------------------------------------------------------------------ date e parole
def utc(ms):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(ms / 1000))


def roma(ms):
    """Ora italiana: +2 dall'ultima domenica di marzo all'ultima di ottobre (cambio all'una UTC), +1 nel resto dell'anno."""
    a = time.gmtime(ms / 1000).tm_year
    fine_mese = [int(np.datetime64(f"{a}-{m}-31T01:00", "ms").astype(np.int64)) for m in ("03", "10")]
    da, al = (x - ((x // GIORNO + 4) % 7) * GIORNO for x in fine_mese)         # 0 = domenica
    return utc(ms + (2 if da <= ms < al else 1) * ORA)


def prezzo(p):
    if p is None:
        return ""
    cifre = max(2, 4 - int(np.floor(np.log10(abs(p))))) if p else 2
    intero, _, dec = f"{p:,.{min(cifre, 12)}f}".partition(".")
    dec = dec.rstrip("0")
    return intero.replace(",", ".") + "," + (dec if len(dec) >= 2 else dec.ljust(2, "0"))


def euro(x):
    return motivi.num(x, 2) + " €"


# ------------------------------------------------------------------ dati
class Dati:
    """Le candele di questo giro, chiuse entro `fino`. Ogni pezzo si scarica una volta sola."""

    def __init__(self, borsa, fino):
        self.borsa, self.fino, self.memo = borsa, fino, {}

    def _scarica(self, k):
        nome, tf, da = k
        a = self.fino // PASSO[tf] * PASSO[tf]                                 # l'ultima apertura gia' chiusa e' a - passo
        return k, self.borsa.candele(nome, tf, da, a)

    def prepara(self, richieste):
        serve = {}
        for nome, tf, da in richieste:
            vecchio = self.memo.get((nome, tf))
            if vecchio is None or vecchio[0] > da:
                serve[(nome, tf)] = min(da, serve.get((nome, tf), da))
        with ThreadPoolExecutor(8) as v:
            for (nome, tf, da), m in v.map(self._scarica, [(n, tf, da) for (n, tf), da in serve.items()]):
                self.memo[(nome, tf)] = (da, m)

    def grafico(self, nome, tf, da):
        m = self.memo[(nome, tf)][1]
        m = m[m[:, 0] >= da]
        if not len(m):
            return None
        # se in un intervallo nessuno ha scambiato, la candela manca: diventa piatta, all'ultimo prezzo
        i = ((m[:, 0] - m[0, 0]) // PASSO[tf]).astype(int)
        p = np.zeros((i[-1] + 1, 7))
        dove = np.maximum.accumulate(np.where(np.isin(np.arange(len(p)), i), np.searchsorted(i, np.arange(len(p))), 0))
        p[:, 0] = m[0, 0] + np.arange(len(p)) * PASSO[tf]
        p[:, 1:5] = m[dove, 4][:, None]
        p[i] = m
        return Grafico(nome, tf, dict(zip("tohlcvq", p.T)))


def classifica(dati, monete, giorno):
    """La lista ora per ora, dai dieci giorni prima di `giorno`: per ogni ora chiusa le prime sette per salita e l'ultima, fra chi scambia abbastanza."""
    t0, nomi = giorno - 10 * GIORNO, sorted(monete)
    n = int((min(dati.fino, giorno + GIORNO) - t0) // ORA)
    dati.prepara([(m, "1h", t0 - GIORNO) for m in nomi])
    c, q = np.full((len(nomi), n + 24), np.nan), np.full((len(nomi), n + 24), np.nan)
    for j, m in enumerate(nomi):
        x = dati.memo[(m, "1h")][1]
        i = ((x[:, 0] - t0) // ORA + 24).astype(int)
        ok = (i >= 0) & (i < n + 24)
        c[j, i[ok]], q[j, i[ok]] = x[ok, 4], x[ok, 6]
    var = (c[:, 24:] / c[:, :-24] - 1) * 100
    s = np.cumsum(np.nan_to_num(q), axis=1)
    scambi = (s[:, 24:] - s[:, :-24]) * dati.borsa.scambi                       # riportati alla misura di Binance, quella su cui il modello ha imparato
    eta = (t0 + np.arange(n)[None] * ORA - np.array([monete[m] for m in nomi], float)[:, None]) / ORA
    v = np.where((scambi >= IN_BINANCE) & (eta >= ETA), var, np.nan)
    if "BTC" in nomi:
        v[nomi.index("BTC")] = np.nan
    posto, quanti = np.zeros((len(nomi), n), int), np.isfinite(v).sum(0)
    ordine, col = np.argsort(np.where(np.isfinite(v), -v, np.inf), axis=0, kind="stable"), np.arange(n)
    for r in range(min(QUANTE, len(nomi))):
        ok = quanti > r
        posto[ordine[r][ok], col[ok]] = r + 1
    ok = quanti > QUANTE
    posto[ordine[np.maximum(quanti - 1, 0), col][ok], col[ok]] = -1
    k = np.arange(1, n + 1)
    ore = k - np.maximum.accumulate(np.where(posto != 0, 0, k), axis=1)
    return {"t0": t0, "nomi": nomi, "posto": posto, "var": np.nan_to_num(var), "scambi": scambi, "ore": ore}


def posto_di(lis, nome, fine):
    """Che posto aveva la moneta nell'ultima ora gia' chiusa, a ogni istante di `fine`."""
    j, h = lis["nomi"].index(nome), (fine - lis["t0"]) // ORA - 1
    ok, h = (h >= 0) & (h < lis["posto"].shape[1]), np.clip(h, 0, lis["posto"].shape[1] - 1)
    x = {"posto": lis["posto"][j][h], "var24": lis["var"][j][h], "scambi": lis["scambi"][j][h], "ore": lis["ore"][j][h]}
    return {k: np.where(ok, y, 0).astype(float) for k, y in x.items()}, np.ones(len(fine), bool) if nome == "BTC" else ok & (lis["posto"][j][h] != 0)


# ------------------------------------------------------------------ decisioni
def nuove(dati, monete, da, partenza):
    """Tutte le occasioni buone il cui ingresso si e' visto fra `da` e adesso, nell'ordine in cui si vengono a sapere. Restituisce anche la lista di adesso."""
    fino, fuori, viste, lis = dati.fino, [], 0, None
    giorni = range((da - PASSO["30m"]) // GIORNO * GIORNO, fino, GIORNO)
    for D in giorni:
        lis = classifica(dati, monete, D)
        tratti = {tf: (max(da - PASSO[tf] + 1, D, partenza), min(fino - PASSO[tf] + 1, D + GIORNO)) for tf in ("5m", "30m")}
        if all(a >= b for a, b in tratti.values()):
            continue
        h = [int(np.clip((x - lis["t0"]) // ORA - 1, 0, lis["posto"].shape[1] - 1)) for x in (min(a for a, _ in tratti.values()), max(b for _, b in tratti.values()))]
        chi = ["BTC"] + [m for j, m in enumerate(lis["nomi"]) if m != "BTC" and (lis["posto"][j, h[0]:h[1] + 1] != 0).any()]
        dati.prepara([(m, tf, D - g * GIORNO) for m in chi for tf, g in STORIA.items()])
        btc = dati.grafico("BTC", "5m", D - STORIA["5m"] * GIORNO)
        for m in chi:
            g = {tf: dati.grafico(m, tf, D - n * GIORNO) for tf, n in STORIA.items()}
            if any(x is None or x.n < 30 for x in g.values()) or g["5m"].n < 600:
                continue                                                        # moneta troppo giovane: le medie non dicono ancora niente
            for tf, (a, b) in tratti.items():
                if a >= b:
                    continue
                posto, dentro = posto_di(lis, m, g[tf].t + g[tf].passo)
                x, n = O.occasioni(g[tf], {k: g[k] for k in ("30m", "4h", "1d")}, btc, posto, dentro, a, b)
                viste += n
                fuori += [{**o, "ancora": D, "fin": 0.0} for o in x]
    fuori.sort(key=lambda o: (o["entra"] + PASSO[o["tf"]], o["entra"], MINUTI[o["tf"]], o["ordine_tec"], o["moneta"]))
    return fuori, viste, lis


def aggiorna_aperte(dati, ops):
    """Le operazioni non ancora chiuse, con le candele nuove; il finanziamento pagato fin qui."""
    aperte = [o for o in ops if o["esce"] is None]
    dati.prepara([(o["moneta"], o["tf"], o["ancora"] - STORIA[o["tf"]] * GIORNO) for o in aperte])
    for o in aperte:
        o.update(O.rivedi(o, dati.grafico(o["moneta"], o["tf"], o["ancora"] - STORIA[o["tf"]] * GIORNO)))
    for o in ops:
        if o in aperte or "fin_fatto" not in o:
            fine = o["esce"] or dati.fino
            o["fin"] = sum(r for _, r in dati.borsa.finanziamento(o["moneta"], o["entra"], fine)) * 100 if fine - o["entra"] > 0 else 0.0
            if o["esce"]:
                o["fin_fatto"] = True


class Memoria:
    """Lo stato interno: si salva e si ricarica identico."""

    def __init__(self, d=None, partenza=0):
        d = d or {"partenza": partenza, "fatto": partenza, "operazioni": {}, "conti": {}, "decisioni": [], "viste": 0, "buone": 0}
        self.partenza, self.fatto, self.ops, self.decisioni, self.viste, self.buone = (d[k] for k in ("partenza", "fatto", "operazioni", "decisioni", "viste", "buone"))
        self.conti = {}
        for k, v in VIE.items():
            c, x = C.Conto(**v), d["conti"].get(k)
            if x:
                c.soldi, c.oggi, c.inizio, c.fine = x["soldi"], x["oggi"], x["inizio"], x["fine"]
                c.aperte = [{**p, "op": self.ops[p["op"]]} for p in x["aperte"]]
                c.chiuse = [{**p, "op": self.ops[p["op"]]} for p in x["chiuse"] if p["op"] in self.ops]
            self.conti[k] = c

    def scrivi(self):
        # delle operazioni finite da piu' di due giorni resta la riga in operazioni.csv
        vive = {p["op"]["id"] for c in self.conti.values() for p in c.aperte}
        tiene = {i: o for i, o in self.ops.items() if i in vive or o["esce"] is None or o["esce"] > self.fatto - 2 * GIORNO}
        riga = lambda p: {**p, "op": p["op"]["id"]}
        return {"partenza": self.partenza, "fatto": self.fatto, "operazioni": tiene, "decisioni": self.decisioni[-60:], "viste": self.viste, "buone": self.buone,
                "conti": {k: {"soldi": c.soldi, "oggi": c.oggi, "inizio": c.inizio, "fine": c.fine, "aperte": [riga(p) for p in c.aperte],
                              "chiuse": [riga(p) for p in c.chiuse if p["op"]["id"] in tiene]} for k, c in self.conti.items()}}


NO = {"fermo": "oggi ha già perso il 4%: fermo fino a domani", "posti": "ha già quattro operazioni aperte", "gia' dentro": "è già dentro su questa moneta",
      "conto finito": "il conto non basta più per aprire un'operazione", "ordine piccolo": "l'ordine sarebbe sotto il minimo della borsa"}


def decidi(mem, eventi):
    """Le occasioni, una alla volta: la versione «rischio 1%» sceglie, le altre la copiano."""
    for o in eventi:
        mem.buone += 1
        p = mem.conti["rischio1"].valuta(o)
        si = isinstance(p, dict)
        if si:
            mem.ops[o["id"]] = o
            for k, c in mem.conti.items():
                if k != "rischio1":
                    c.valuta(o, decide=False)
        verso = "al rialzo" if o["lato"] > 0 else "al ribasso"
        mem.decisioni.append({"t": o["entra"] + PASSO[o["tf"]], "op": o["id"] if si else None,
                              "testo": f"{o['moneta']}, «{o['figura']}» {verso} a {MINUTI[o['tf']]} minuti: " + ("entra" if si else "non entra, " + NO[p])})


# ------------------------------------------------------------------ file per il sito e per l'app
def perche_entra(o):
    t = f"{o['figura']} a {MINUTI[o['tf']]} minuti: {'compro' if o['lato'] > 0 else 'vendo'} a {prezzo(o['prezzo0'])}. Voto più alto di {motivi.num(min(o['cento'], 99.9))} occasioni su 100"
    t += f"; a favore: {', '.join(o['pro'])}" if o["pro"] else ""
    return t + (f"; contro: {', '.join(o['contrari'][:2])}" if o["contrari"] else "")


def riga_csv(via, p):
    o, leva, r = p["op"], VIE[via].get("leva"), p["r"]
    lordo, fin, fine, a, esce = C.netto(o, senza=True), -o["lato"] * o["fin"] * p["valore"] / 100, o["motivo"], o["uscita0"], motivi.uscita(o)
    if p["liquidata"]:                                                          # la chiude la borsa, al suo prezzo: si perde tutta la garanzia
        lordo, fin, fine = C.soglia_liquidazione(leva), 0.0, "liquidazione"
        a, esce = o["prezzo0"] * (1 + o["lato"] * lordo / 100), f"la borsa ha chiuso la posizione: il prezzo è andato contro del {motivi.num(-lordo, 0)}% e la garanzia è persa"
    return dict(zip(COLONNE, [f"v_bull_{via}", "fuori concorso", "scalping_the_bull", o["tf"], via, utc(o["entra"]), roma(o["entra"]), utc(o["esce"]), roma(o["esce"]), "long" if o["lato"] > 0 else "short",
                              f"{o['prezzo0']:.8g}", "" if o["stop"] is None else f"{o['stop']:.8g}", "" if o["obiettivo"] is None else f"{o['obiettivo']:.8g}", f"{a:.8g}", fine,
                              f"{lordo:.4f}", f"{r:.4f}", f"{p['euro'] / p['prima'] * 100:.4f}", f"{p['valore'] / p['prima']:.4f}" if not leva else str(leva),
                              f"ENTRATA: {perche_entra(o)}. USCITA: {esce}, a {prezzo(a)}.",
                              f"{p['prima']:.6f}", f"{p['euro']:.6f}", f"{p['dopo']:.6f}", f"{o['moneta']}_USDT", o["figura"], o["id"], f"{p['valore']:.4f}", f"{p['garanzia']:.4f}",
                              f"{(lordo - r) * p['valore'] / 100 + fin:.6f}", f"{fin:.6f}", "si" if p["liquidata"] else "no", str(o["entra"]), str(o["esce"])]))


def leggi_csv(f):
    if not f.exists():
        return []
    with open(f, encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def scrivi(f, testo):
    prov = f.with_suffix(f.suffix + ".parte")
    prov.write_bytes(testo.encode())
    prov.replace(f)


def situazione(via, c, dati):
    """Le posizioni aperte di una versione, col guadagno del momento."""
    fuori = []
    for p in c.aperte:
        o = p["op"]
        e, r, liquidata = c.esito(p)
        x = {"mercato": f"{o['moneta']}_USDT", "lato": "long" if o["lato"] > 0 else "short", "figura": o["figura"], "timeframe": o["tf"], "entrata_utc": utc(o["entra"]), "entrata_roma": roma(o["entra"]),
             "prezzo_entrata": o["prezzo0"], "stop": o["stop"], "obiettivo": o["obiettivo"], "prezzo_adesso": o["uscita0"], "guadagno_eur": round(e, 4), "guadagno_pct_del_valore": round(r, 4),
             "valore_eur": round(p["valore"], 4), "leva": c.leva or round(p["valore"] / max(c.soldi, 1e-9), 3), "perche": f"ENTRATA: {perche_entra(o)}"}
        if c.leva:
            x.update(margine_eur=round(p["garanzia"], 4), prezzo_liquidazione=float(f"{o['prezzo0'] * (1 + o['lato'] * C.soglia_liquidazione(c.leva) / 100):.8g}"), liquidata=liquidata)
        fuori.append(x)
    return fuori


def riga_gara(via, c, righe, posizioni, mem, fino):
    """La stessa forma delle altre strategie della gara: la leggono il sito e l'app."""
    soldi = c.soldi
    adesso = soldi + sum(x["guadagno_eur"] for x in posizioni)
    ordini, giri = [], []
    for r in righe:
        su, v, prima = r["lato"] == "long", float(r["valore_eur"]), float(r["capitale_prima_eur"])
        peso, costi = round((1 if su else -1) * v / max(prima, 1e-9), 3), float(r["costi_eur"])
        entra, esce = r["perche"].split(". USCITA: ")
        ordini.append({"t": int(r["entrata_ms"]) // 1000, "m": r["mercato"], "lato": "compra" if su else "vendi", "prezzo": float(r["prezzo_entrata"]), "eur": round(v, 2), "costo": round(costi / 2, 4),
                       "prima": 0.0, "dopo": peso, "cosa": f"Va {'long' if su else 'short'} su {r['mercato'].split('_')[0]} (0 → {round(abs(peso) * 100)}%)", "motivo": entra.removeprefix("ENTRATA: ")})
        ordini.append({"t": int(r["uscita_ms"]) // 1000, "m": r["mercato"], "lato": "vendi" if su else "compra", "prezzo": float(r["prezzo_uscita"]), "eur": round(v, 2), "costo": round(costi / 2, 4),
                       "prima": peso, "dopo": 0.0, "cosa": f"Chiude il {'long' if su else 'short'} su {r['mercato'].split('_')[0]}", "motivo": esce})
        lordo = float(r["pct_prima_costi"]) * v / 100
        giri.append({"m": r["mercato"], "v": 1 if su else -1, "te": int(r["entrata_ms"]) // 1000, "pe": float(r["prezzo_entrata"]), "tu": int(r["uscita_ms"]) // 1000, "pu": float(r["prezzo_uscita"]),
                     "eur": round(v, 2), "n": 2, "lordo": round(lordo, 4), "costi": round(costi, 4), "swap": round(float(r["finanziamento_eur"]), 4), "netto": round(float(r["risultato_eur"]), 4),
                     "me": entra.removeprefix("ENTRATA: "), "mu": esce})
    for x in posizioni:
        su, peso = x["lato"] == "long", round((1 if x["lato"] == "long" else -1) * x["valore_eur"] / max(soldi, 1e-9), 3)
        t = int(np.datetime64(x["entrata_utc"].replace(" ", "T"), "s").astype(np.int64))
        ordini.append({"t": t, "m": x["mercato"], "lato": "compra" if su else "vendi", "prezzo": x["prezzo_entrata"], "eur": round(x["valore_eur"], 2), "costo": round(x["valore_eur"] * (C.MERCATO + C.SCIVOLO) / 100, 4),
                       "prima": 0.0, "dopo": peso, "cosa": f"Va {'long' if su else 'short'} su {x['mercato'].split('_')[0]} (0 → {round(abs(peso) * 100)}%)", "motivo": x["perche"].removeprefix("ENTRATA: ")})
    ordini.sort(key=lambda o: o["t"])
    curva, valore, k = [], 100.0, 0
    for d in range(mem.partenza // GIORNO + 1, fino // GIORNO + 1):             # il valore a ogni mezzanotte UTC
        while k < len(righe) and int(righe[k]["uscita_ms"]) <= d * GIORNO:
            valore, k = float(righe[k]["capitale_dopo_eur"]), k + 1
        curva.append([d * 86_400, round(valore / 100 - 1, 4)])
    curva = [[mem.partenza // 1000, 0.0]] + curva + [[fino // 1000, round(adesso / 100 - 1, 4)]]
    ultimo = ordini[-1] if ordini else None
    if c.fine:
        testo = f"Conto azzerato il {roma(c.fine)[:10]}: quello che resta non basta per aprire un'operazione"
    elif posizioni:
        testo = "; ".join(f"Tiene il {x['lato']} su {x['mercato'].split('_')[0]} dal {x['entrata_roma']} a {prezzo(x['prezzo_entrata'])}, adesso {euro(x['guadagno_eur'])}" for x in posizioni)
    else:
        testo = "Fuori dal mercato: aspetta una figura con un voto abbastanza alto"
    return {"id": f"v_bull_{via}", "nome": NOMI[via], "gruppo": "fuori concorso", "tf": "5m", "origine": ORIGINE,
            "descrizione": COME[via] + REGOLA + ESAME[via] + VISTI,
            "valore": round(adesso, 6), "rendimento": round(adesso / 100 - 1, 6), "pesi": {x["mercato"]: round((1 if x["lato"] == "long" else -1) * x["valore_eur"] / max(soldi, 1e-9), 4) for x in posizioni},
            "n_ordini": len(ordini), "ultimo_ordine": None if not ultimo else {"tempo": ultimo["t"], "mercato": ultimo["m"], "lato": ultimo["lato"], "prezzo": ultimo["prezzo"], "importo_eur": ultimo["eur"],
                                                                              "costo_eur": ultimo["costo"], "peso_prima": ultimo["prima"], "peso_dopo": ultimo["dopo"], "conto_eur": round(soldi, 4),
                                                                              "motivo": ultimo["motivo"], "cosa": ultimo["cosa"]},
            "costi": round(sum(o["costo"] for o in ordini), 6), "curva": curva, "ordini_recenti": [{k: v for k, v in o.items() if k != "costo"} for o in ordini[-20:]], "operazioni": ordini[-60:], "giri": giri[-60:],
            "racconto": {"adesso": testo, "deciso_il": fino // 1000, "serve": "Entra quando una moneta della lista tocca il livello di una figura e il voto del modello è fra i migliori due su cento; "
                         "esce allo stop, al traguardo, se la candela si ferma mentre è in guadagno o se la figura non vale più", "decisioni": mem.viste, "con_ordine": len(ordini), "senza_ordine": max(0, mem.viste - len(ordini)),
                         "giornale": [{"t": d["t"] // 1000, "ordini": [f"Entra su {d['testo'].split(',')[0]}"] if d["op"] else [], "motivo": d["testo"]} for d in reversed(mem.decisioni[-60:])]}}


def file_del_giro(cartella, mem, dati, lis, avvisi, secondi):
    """operazioni.csv, stato.json, lista.json. Restituisce le differenze trovate nelle operazioni gia' scritte."""
    fino, f = mem.fatto, cartella / "operazioni.csv"
    vecchie = leggi_csv(f)
    gia = {(r["id"], r["operazione"]): r for r in vecchie}
    conti, tutte, differenze, nuove_ = {}, list(vecchie), [], 0
    for k, c in mem.conti.items():
        c = copy.deepcopy(c)
        c.chiudi(fino)                                                          # solo per i file: nel conto vero le uscite si applicano quando arriva l'operazione dopo
        conti[k] = c
        for p in c.chiuse:
            r = {x: str(y) for x, y in riga_csv(k, p).items()}
            v = gia.get((r["id"], r["operazione"]))
            if v is None:
                tutte.append(r)
                nuove_ += 1
            elif any(v[x] != r[x] for x in COLONNE):
                differenze.append({"id": r["id"], "operazione": r["operazione"], "campi": [x for x in COLONNE if v[x] != r[x]]})
    tutte.sort(key=lambda r: (int(r["uscita_ms"]), int(r["entrata_ms"]), r["id"]))
    testo = io.StringIO()
    w = csv.DictWriter(testo, COLONNE, lineterminator="\n")
    w.writeheader()
    w.writerows(tutte)
    scrivi(f, testo.getvalue())
    combinazioni = []
    for via in NOMI:
        c, righe = conti[via], [r for r in tutte if r["id"] == f"v_bull_{via}"]
        pos, vinte = situazione(via, c, dati), sum(float(r["risultato_eur"]) > 0 for r in righe)
        ult = righe[-1] if righe else None
        combinazioni.append({"id": f"v_bull_{via}", "gruppo": "fuori concorso", "gruppo_nome": "fuori concorso", "strategia": "scalping_the_bull", "nome": NOMI[via], "timeframe": "5m e 30m", "variante": via,
                             "capitale_eur": round(c.soldi, 4), "risultato_pct": round(c.soldi - 100, 4), "capitale_costi_doppi_eur": round(conti[via + "_doppi"].soldi, 4), "operazioni": len(righe), "vinte": vinte,
                             "perse": len(righe) - vinte, "liquidazioni": sum(r["liquidata"] == "si" for r in righe), "conto_azzerato": roma(c.fine)[:10] if c.fine else None,
                             "posizione_adesso": "fuori" if not pos else ", ".join(f"{'compra' if x['lato'] == 'long' else 'vendi'} {x['mercato'].split('_')[0]}" for x in pos), "posizione": pos[0] if pos else None,
                             "posizioni": pos, "perche_adesso": (g := riga_gara(via, c, righe, pos, mem, fino))["racconto"]["adesso"],
                             "ultima_operazione": None if not ult else {k: ult[k] for k in ("entrata_roma", "uscita_roma", "lato", "mercato", "pct_dopo_costi", "conto_pct_dopo_costi", "perche")}, "riga_gara": g})
    adesso = [] if lis is None else [(int(lis["posto"][j, -1]), m, float(lis["var"][j, -1]), float(lis["scambi"][j, -1]) / dati.borsa.scambi) for j, m in enumerate(lis["nomi"]) if lis["posto"][j, -1]]
    lista = [{"posto": p, "moneta": m, "in_24_ore_pct": round(v, 2), "scambi_24_ore_usd": round(q)} for p, m, v, q in sorted(adesso, key=lambda x: (x[0] < 0, x[0]))]
    stato = {"nota": "SOLDI FINTI. Bot nostro, che applica da solo una versione semplificata delle tecniche di Scalping The Bull: nella prova sul passato perde, dopo i costi. Non dice quanto guadagna chi le usa a mano. Nessuna strategia garantisce un guadagno.", "origine": ORIGINE,
             "aggiornato_utc": utc(fino), "aggiornato_roma": roma(fino), "partenza": {"dal_utc": utc(mem.partenza), "dal_roma": roma(mem.partenza)}, "capitale_iniziale_eur": 100.0, "rischio_per_operazione": C.RISCHIO,
             "fonti": {"dal_vivo": f"{dati.borsa.nome}, futures senza scadenza in USDT, dati pubblici"}, "avvisi": avvisi, "lista": lista,
             "controllo_operazioni_chiuse": {"ok": not differenze, "operazioni_controllate": sum(len(c.chiuse) for c in conti.values()), "differenze": differenze},
             "riepilogo": {"combinazioni": len(combinazioni), "con_posizione_aperta": sum(bool(x["posizioni"]) for x in combinazioni), "operazioni_chiuse": sum(x["operazioni"] for x in combinazioni), "operazioni_nuove_in_questo_giro": nuove_,
                           "occasioni_guardate": mem.viste, "occasioni_buone": mem.buone},
             "combinazioni": combinazioni, "richieste": getattr(dati.borsa, "richieste", 0), "secondi_del_giro": round(secondi(), 1)}
    scrivi(cartella / "stato.json", json.dumps(stato, ensure_ascii=False, indent=1))
    if lista:
        scrivi(cartella / "lista.json", json.dumps({"aggiornato_utc": utc(fino), "lista": lista}, ensure_ascii=False, indent=1))
    return differenze


def impostazioni(partenza, borsa):
    return {"nota": "Gara delle tecniche di Scalping The Bull con SOLDI FINTI. La partenza non si cambia.", "partenza_utc": utc(partenza), "partenza_roma": roma(partenza), "partenza_ms": partenza, "capitale_iniziale_eur": 100.0,
            "fonte_dal_vivo": f"{borsa.nome}, futures senza scadenza in USDT", "mercati": "tutte le cripto della borsa; esclusi i futures su azioni e materie prime e le monete ferme sul dollaro",
            "lista": {"prime": QUANTE, "ultime": 1, "scambi_minimi_al_giorno_su_binance_usd": IN_BINANCE, "rapporto_scambi_binance_su_questa_borsa": borsa.scambi, "ore_minime_dalla_quotazione": ETA, "sempre_guardata": "BTC"},
            "regola": {"figure": len(O.TECNICHE), "grafici": ["5m", "30m"], "prende": "le occasioni col voto fra i migliori 2 su 100", "voto_minimo": O.SOGLIA, "modello_allenato_fino_a_utc": utc(O.MODELLO["fino_a"])},
            "posizioni_insieme": C.POSTI, "ferma_la_giornata_dopo_una_perdita_del": C.FERMO,
            "versioni": {"v_bull_rischio1": {"rischio_per_operazione": C.RISCHIO, "valore_massimo_per_operazione": "1 volta il conto", "leva_massima": C.POSTI, "chi_decide": "sceglie lei le operazioni"},
                         "v_bull_leva10": {"leva": 10, "margine": "isolato", "quota_del_conto_a_garanzia": C.MARGINE, "da_dove_viene": "il consiglio a chi inizia nel video cjjh-3BsIBQ (6:58): 10 euro su un conto di 100",
                                           "liquidazione_a_pct": C.soglia_liquidazione(10), "chi_decide": "copia le operazioni di v_bull_rischio1"},
                         "v_bull_leva10_piena": {"leva": 10, "margine": "isolato", "quota_del_conto_a_garanzia": 1.0, "liquidazione_a_pct": C.soglia_liquidazione(10),
                                                 "da_dove_viene": "nel 2021 usava tutto il conto futures (video jDRcTtgi0pQ), oggi dice leva 10 al massimo (video 0EVKMQgHbLY)",
                                                 "chi_decide": "copia le operazioni di v_bull_rischio1, una alla volta: salta quelle che arrivano mentre è dentro"}},
            "costi_per_lato_pct": {"mercato": C.MERCATO, "limite": C.LIMITE, "scivolo": C.SCIVOLO, "scivolo_bitcoin_ether": C.SCIVOLO_GRANDI, "finanziamento": "quello vero della borsa"}, "ordine_minimo_usd": C.MINIMO}


def giro(borsa, cartella, adesso=None):
    """Un giro intero. `adesso` in millisecondi serve alle prove."""
    c0, cartella = time.time(), Path(cartella)
    secondi = lambda: time.time() - c0
    fino = ((adesso or int(time.time() * 1000)) - 60_000) // CINQUE * CINQUE     # un minuto di margine: la borsa deve aver finito di scrivere la candela
    f, avvisi, lis = cartella / "memoria.json", [], None
    mem = Memoria(json.loads(f.read_text("utf-8"))) if f.exists() else Memoria(partenza=fino)
    if not (cartella / "impostazioni.json").exists():
        scrivi(cartella / "impostazioni.json", json.dumps(impostazioni(mem.partenza, borsa), ensure_ascii=False, indent=1))
    dati = Dati(borsa, fino)
    prima = json.dumps(mem.scrivi())
    try:
        monete = borsa.monete()
        if len(monete) < 50 or "BTC" not in monete:
            raise ErroreBorsa(f"la borsa ha dato solo {len(monete)} monete")
        eventi, viste, lis = nuove(dati, monete, mem.fatto, mem.partenza) if fino > mem.fatto else ([], 0, classifica(dati, monete, (fino - 1) // GIORNO * GIORNO))
        aggiorna_aperte(dati, list(mem.ops.values()) + eventi)
        mem.viste += viste
        decidi(mem, eventi)
        mem.fatto = max(fino, mem.fatto)
    except ErroreBorsa as e:
        avvisi.append(f"{borsa.nome} non ha risposto ({e}): niente decisioni in questo giro, il prossimo recupera")
        mem, lis = Memoria(json.loads(prima)), None                              # si torna a com'era: o un giro intero, o niente
    differenze = file_del_giro(cartella, mem, dati, lis, avvisi, secondi)
    scrivi(f, json.dumps(mem.scrivi(), ensure_ascii=False))
    return mem, differenze, avvisi, secondi()


def main(parole=None, b=None, adesso=None):
    z = argparse.ArgumentParser()
    z.add_argument("--cartella", default=str(QUI))
    q = z.parse_args(parole)
    Path(q.cartella).mkdir(parents=True, exist_ok=True)
    b = b or Okx()
    mem, differenze, avvisi, s = giro(b, q.cartella, adesso)
    print(f"fatto fino alle {utc(mem.fatto)} UTC in {s:.0f} s, {b.richieste} richieste | occasioni guardate {mem.viste}, buone {mem.buone} | aperte {len(mem.conti['rischio1'].aperte)} | conti: "
          + ", ".join(f"{k} {c.soldi:.2f}" for k, c in mem.conti.items()))
    for x in avvisi:
        print("AVVISO:", x)
    if differenze:
        print("OPERAZIONI CHIUSE CAMBIATE:", differenze[:5])
    return 2 if differenze else 0


if __name__ == "__main__":
    sys.exit(main())
