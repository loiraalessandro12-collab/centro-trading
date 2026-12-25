# -*- coding: utf-8 -*-
"""Trova le occasioni su un grafico e da' loro il voto: stesse figure, stessi occhi e stesso modello della prova sul passato."""
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

import motivi
import occhi
from nucleo import MINUTI, Segnale, simula

QUI = Path(__file__).resolve().parent
NOMI = json.loads((QUI / "nomi.json").read_text("utf-8"))
MODELLO = json.loads((QUI / "modello.json").read_text("utf-8"))
SOGLIA = max(MODELLO["soglia"], 0.0)
VISTA = occhi.VERSO + occhi.NEUTRE + ["spazio", "appoggio"]
SEGNALE = ["dal_livello", "al_bersaglio", "allo_stop", "attesa", "voto", "concordi", "contrari", "arrivo"]
assert MODELLO["colonne"] == VISTA + SEGNALE + ["tecnica", "lato", "tf"], "il modello guarda cose diverse da queste"


def _carica(nome):
    s = importlib.util.spec_from_file_location("tecnica_" + nome.replace("-", "_"), QUI / "tecniche" / f"{nome}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


TECNICHE = [(k, _carica(k)) for k in MODELLO["tecniche"]]


def stanche(g, lato):
    """Candela stanca (DGCx0HJmND8): terza candela di fila nel verso giusto con il corpo sempre piu' corto, oppure una corta dopo due grandi."""
    b, a = g.corpo, g.atr
    v = (g.verde if lato > 0 else g.c < g.o)
    x = np.zeros(g.n, bool)
    b0, b1, b2 = b[2:], b[1:-1], b[:-2]
    grandi = (b2 >= a[2:]) & v[:-2]
    x[2:] = grandi & v[1:-1] & (((b0 < b1) & (b1 < b2)) | ((b1 >= a[2:]) & (b0 < (b1 + b2) / 6)))
    return x


def distanza(prezzo, meta, lato):
    return (meta / prezzo - 1) * 100 * lato if meta == meta else np.nan


def giudica(x):
    """Il voto del modello (guadagno previsto, in candele medie) e quanto ha pesato ogni cosa guardata."""
    pesi, voto, n = [0.0] * len(x), 0.0, len(MODELLO["modelli"])
    for m in MODELLO["modelli"]:
        y = m["base"]
        for t in m["alberi"]:
            c, s, a, b, manca, v, k = t["c"], t["s"], t["a"], t["b"], t["m"], t["v"], 0
            while c[k] >= 0:
                q, z = x[c[k]], s[k]
                sinistra = manca[k] == 1 if q != q else q in z if isinstance(z, list) else q <= z
                dopo = a[k] if sinistra else b[k]
                pesi[c[k]] += (v[dopo] - v[k]) / n
                k = dopo
            y += v[k]
        voto += y / n
    return voto, pesi


def esito(g, op):
    """Che cosa e' successo dopo l'ingresso, con le candele che ci sono. `esce` = None se l'operazione e' ancora aperta."""
    aperta = op["motivo"] == "aperta"
    return {"prezzo0": op["prezzo0"], "uscita0": op["uscita0"], "limite_entra": bool(op["limite_entra"]), "limite_esce": bool(op["limite_esce"]),
            "contro": op["massimo_contro"], "motivo": op["motivo"], "esce": None if aperta else int(g.t[op["esce"]] + g.passo)}


def occasioni(g, alti, btc, posto, dentro, da, a):
    """Le operazioni con ingresso deciso fra `da` e `a` (chiusura dell'ultima candela prima dell'ingresso) che il modello mette fra le migliori."""
    viste, fine = occhi.guarda(g, alti, btc, posto), g.t + g.passo
    stanca = {1: stanche(g, 1), -1: stanche(g, -1)}
    vivi = {L: np.zeros((len(TECNICHE), g.n + 1), np.int16) for L in (1, -1)}
    segnali, trovate, viste_tutte = [], {}, 0
    for it, (_, m) in enumerate(TECNICHE):
        if g.tf not in m.TF:
            continue
        for s in m.cerca(g):
            segnali.append((it, s))
            vivi[s.lato][it, s.i] += 1
            vivi[s.lato][it, min(g.n, s.i + 13)] -= 1
    attive = {L: (np.cumsum(v, 1)[:, :-1] > 0).sum(0) for L, v in vivi.items()}
    primo = int(np.searchsorted(fine, da))
    for it, s in segnali:
        if s.i + s.valido <= primo:                                 # l'ordine era gia' scaduto prima di `da`
            continue
        op = simula(g, s, aperte=True)
        if op is None or not dentro[op["entra"] - 1] or not da <= fine[op["entra"] - 1] < a:
            continue
        L, j, p = s.lato, op["entra"] - 1, op["prezzo"]
        chiave = (it, L, op["entra"], float(f"{p:.6g}"))
        if chiave in trovate and trovate[chiave][1].voto >= s.voto:
            continue
        trovate[chiave] = (it, s, op, L, j, p)
    fuori = []
    for it, s, op, L, j, p in trovate.values():
        v = occhi.dal_lato(viste, j, L)
        atr = v["atr"]
        fermo = s.stop if s.stop == s.stop else s.rientro if s.rientro == s.rientro else s.annulla_chiusura
        x = [v[k] for k in VISTA] + [distanza(g.c[j], s.livello, L) / atr, distanza(p, s.bersaglio, L) / atr, -distanza(p, fermo, L) / atr, op["entra"] - s.i,
                                     s.voto, attive[L][j], attive[-L][j], distanza(g.o[op["entra"]], p, L) / atr, it, L, MINUTI[g.tf]]
        x = [float(k) for k in np.array(x, np.float32)]             # il modello ha imparato su numeri a precisione semplice
        voto, pesi = giudica(x)
        viste_tutte += 1
        if voto < SOGLIA:
            continue
        pro, contro = motivi.motivi(MODELLO["colonne"], x, pesi, L, g.tf, atr)
        nome = TECNICHE[it][0]
        # quante occasioni su 100 avevano un voto piu' basso di questo
        cento = float(np.searchsorted(MODELLO["scala"], voto)) / len(MODELLO["scala"]) * 100
        fuori.append({"id": f"{g.moneta}-{g.tf}-{nome}-{'L' if L > 0 else 'S'}-{int(g.t[op['entra']]) // 60_000}", "moneta": g.moneta, "nome": g.moneta, "tf": g.tf, "tecnica": nome, "figura": NOMI[nome],
                      "lato": L, "entra": int(g.t[op["entra"]]), "atr": atr, "voto": voto, "cento": cento, "pro": pro, "contrari": contro, "livello": float(s.livello),
                      "stop": None if fermo != fermo else float(fermo), "obiettivo": None if s.bersaglio != s.bersaglio else float(s.bersaglio), "verso": s.verso, "segui": s.segui,
                      "ordine_tec": it, "segnale": {k: (None if isinstance(y, float) and y != y else y) for k, y in asdict(s).items() if k != "forma"}, "t_segnale": int(g.t[s.i]),
                      **esito(g, simula(g, s, aperte=True, stanca=stanca[L]))})
    return fuori, viste_tutte


def rivedi(op, g):
    """Un'operazione ancora aperta, con le candele nuove."""
    d = {k: (float("nan") if y is None else y) for k, y in op["segnale"].items()}
    s = Segnale(**{**d, "i": int(np.searchsorted(g.t, op["t_segnale"]))})
    return esito(g, simula(g, s, aperte=True, stanca=stanche(g, s.lato)))
