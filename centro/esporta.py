"""ESPORTA il centro di controllo come SITO STATICO (cartella con pagina + file JSON), senza server.

Fa un giro completo (candele e prezzi da Kraken, arena, storico) e scrive tutto in una cartella che si può
pubblicare dove si vuole: un sito gratuito, un'app che legge gli stessi file, o anche solo il PC.
È il pezzo che un servizio esterno (per esempio GitHub, ogni ora) può lanciare da solo, anche a PC spento.

Uso: python -B centro/esporta.py [cartella]      (predefinita: centro/sito)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys

QUI = os.path.dirname(os.path.abspath(__file__))
RADICE = os.path.dirname(QUI)
sys.path.insert(0, RADICE)

from centro import server as SV  # noqa: E402


def scrivi(cartella: str, nome: str, obj) -> None:
    with open(os.path.join(cartella, nome), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, default=SV._num, separators=(",", ":"))


def carica_storico_fisso(cartella: str) -> None:
    """Lo storico (prove dal 2018) salvato da centro/prepara_storico.py."""
    for s in SV.A.STRATEGIE:
        p = os.path.join(cartella, f"storico_{s['id']}.json")
        if os.path.exists(p):
            SV.S.storico[s["id"]] = json.load(open(p, encoding="utf-8"))
    for m in ("BTC_EUR", "ORO_EUR"):
        p = os.path.join(cartella, f"storiche_{m}.json")
        if os.path.exists(p):
            SV.S.candele_storiche[m] = json.load(open(p, encoding="utf-8"))
    SV.S.pronto_storico = True


ORO_MINUTO = os.path.join(RADICE, "torneo", "oro_minuti", "dal_vivo")
COLONNE_OP = ("id", "gruppo", "strategia", "timeframe", "variante", "entrata_utc", "entrata_roma", "uscita_utc", "uscita_roma",
              "lato", "prezzo_entrata", "stop", "obiettivo", "prezzo_uscita", "uscita", "usd_oz_prima_costi",
              "usd_oz_dopo_costi", "conto_pct_dopo_costi", "leva", "perche", "capitale_prima_eur", "risultato_eur",
              "capitale_dopo_eur")
OP_NELLA_PAGINA = 200        # operazioni chiuse della gara al minuto nella pagina (le più recenti)


def esporta_oro_minuto(dati: str) -> None:
    """15/12/2026: la gara al minuto dell'oro (torneo/oro_minuti/dal_vivo, girata da GitHub subito prima) per la scheda
    «Oro al minuto» del cruscotto: stato, ultime operazioni chiuse (colonne lette per nome) e, per le «ore sui minuti»,
    la stessa regola nella gara oraria (stessa famiglia e timeframe; stessa variante = confronto alla pari).
    Se i file mancano o non si leggono, la gara oraria non ne risente: la pagina dice che i dati non ci sono."""
    import csv
    try:
        f = os.path.join(ORO_MINUTO, "stato.json")
        if not os.path.exists(f):
            return
        with open(f, encoding="utf-8") as h:
            stato = json.load(h)
        ops = []
        f = os.path.join(ORO_MINUTO, "operazioni.csv")
        if os.path.exists(f):
            with open(f, encoding="utf-8", newline="") as h:
                ops = [{k: r.get(k, "") for k in COLONNE_OP} for r in csv.DictReader(h)]
        ops.sort(key=lambda r: (r["uscita_utc"], r["entrata_utc"]), reverse=True)
        da_stf = {}
        for c in SV.SOT.COMBINAZIONI:       # le regole dell'oro a 1 ora e 4 ore della gara oraria (v_oro_*)
            da_stf.setdefault((c["famiglia"], c["tf"]), []).append(c)
        arena = SV.S.arena.get(100, {})
        partenze = {s["id"]: s.get("partenza") for s in SV.A.STRATEGIE}
        confronto = {}
        for c in stato.get("combinazioni", []):
            if c.get("gruppo") != "ore_sui_minuti":
                continue
            righe = []
            for o in da_stf.get((c.get("strategia"), c.get("timeframe")), []):
                r = arena.get(o["id"])
                if not r:
                    continue
                righe.append({"id": o["id"], "variante": o["variante"], "stessa_variante": o["variante"] == c.get("variante"),
                              "valore": r["valore"], "rendimento": r["rendimento"], "operazioni": len(r.get("ordini") or []),
                              "partenza": partenze.get(o["id"])})
            righe.sort(key=lambda x: not x["stessa_variante"])
            confronto[c["id"]] = righe
        scrivi(dati, "oro_minuto.json", {"esportato": SV._ora_iso(), "stato": stato, "operazioni": ops[:OP_NELLA_PAGINA],
                                         "operazioni_totali": len(ops), "confronto_gara_oraria": confronto,
                                         "budget_gara_oraria": 100})
    except Exception as e:      # la scheda resta vuota, il resto del sito no
        print("Gara al minuto dell'oro non esportata:", repr(e), flush=True)


BULL = os.path.join(RADICE, "torneo", "scalping_bull")


def bull_in_scala(x: dict, b: int) -> dict:
    """La riga del bot per un conto da b euro: quella da 100 €, in proporzione (il bot fa un conto solo)."""
    if b == 100:
        return x
    x, k = json.loads(json.dumps(x)), b / 100
    x["valore"], x["costi"] = x["valore"] * k, round(x["costi"] * k, 2)
    for o in x["ordini_recenti"] + x["operazioni"] + x["giri"]:
        o.update({c: round(o[c] * k, 2) for c in ("eur", "costo", "lordo", "costi", "swap", "netto") if c in o})
    if x["ultimo_ordine"]:
        x["ultimo_ordine"].update({c: round(x["ultimo_ordine"][c] * k, 2) for c in ("importo_eur", "costo_eur", "conto_eur")})
    x["racconto"]["adesso"] = re.sub(", adesso [^;]*", "", x["racconto"]["adesso"])      # il guadagno scritto è quello su 100 €
    x["descrizione"] += f" Con {b:,} € il conto è quello da 100 €, in proporzione.".replace(",", ".", 1)
    return x


def aggiungi_bull(dati: str, r: dict, b: int) -> None:
    """25/12/2026: il bot delle tecniche di Scalping The Bull (torneo/scalping_bull, girato da GitHub subito prima) entra
    nella gara con le sue tre versioni. Le righe le scrive lui («riga_gara» in stato.json): qui si mettono in fondo alle
    altre, e si copiano i suoi due file per l'app del Playbook (bull_stato.json, bull_operazioni.csv).
    Se mancano o non si leggono, il resto della gara non ne risente."""
    try:
        f = os.path.join(BULL, "stato.json")
        if not os.path.exists(f):
            return
        with open(f, encoding="utf-8") as h:
            righe = [bull_in_scala(c["riga_gara"], b) for c in json.load(h)["combinazioni"]]
        for x in righe:
            scrivi(dati, f"arena_{x['id']}_{b}.json", x)
        for n, m in (("stato.json", "bull_stato.json"), ("operazioni.csv", "bull_operazioni.csv")):
            if os.path.exists(os.path.join(BULL, n)):
                shutil.copy(os.path.join(BULL, n), os.path.join(dati, m))
        campi = ("id", "nome", "gruppo", "tf", "origine", "descrizione")
        r["strategie"] = r["strategie"] + [{**{k: x[k] for k in campi}, "mercati": sorted(x["pesi"]) or ["CRIPTO_USDT"]} for x in righe]
        r["arena"] = r["arena"] + righe
    except Exception as e:
        print("Bot di Scalping The Bull non aggiunto alla gara:", repr(e), flush=True)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(QUI, "sito")
    dati = os.path.join(out, "dati")
    os.makedirs(dati, exist_ok=True)
    import ccxt
    ex = ccxt.kraken({"enableRateLimit": True, "timeout": 20000})
    SV.aggiorna_candele(ex)
    SV.aggiorna_yahoo(forza=True)       # ETF e indici della gara (ricerca di ogni notte)
    SV.aggiorna_tasso_reale()           # tasso reale USA di v_oro_fattori_1g (Tesoro USA, senza chiave)
    SV.aggiorna_monete(ex)
    SV.aggiorna_prezzi(ex)
    SV.ricalcola_arena()
    fisso = os.path.join(QUI, "storico_fisso")
    if not os.path.isdir(os.path.join(RADICE, "torneo", "dati")) and os.path.isdir(fisso):
        carica_storico_fisso(fisso)     # su GitHub i dati storici non ci sono: usa lo storico calcolato sul PC
    else:
        SV.calcola_storico()
    SV.S.fase = None
    for b in SV.BUDGET:
        r = SV.riassunto(b)
        aggiungi_bull(dati, r, b)          # 25/12/2026: le tre versioni del bot di Scalping The Bull
        scrivi(dati, f"stato_{b}.json", r)
        for s in SV.A.STRATEGIE:
            scrivi(dati, f"arena_{s['id']}_{b}.json", SV.S.arena.get(b, {}).get(s["id"], {}))
    for s in SV.A.STRATEGIE:   # i valori giorno per giorno vanno tutti insieme in storico_tutte.json
        scrivi(dati, f"storico_{s['id']}.json", {k: v for k, v in (SV.S.storico.get(s["id"]) or {}).items() if k != "giorni"})
    scrivi(dati, "storico_tutte.json", SV.storico_tutte())
    giri_prova = os.path.join(fisso, "giri_prova.json")
    if os.path.exists(giri_prova):     # 15/12/2026: operazioni chiuse della prova sul passato (centro/prepara_storico.py)
        shutil.copy(giri_prova, os.path.join(dati, "giri_prova.json"))
    esporta_oro_minuto(dati)           # 15/12/2026: la gara al minuto dell'oro, per la scheda «Oro al minuto» del cruscotto
    for tf in ("1h", "1d"):
        for m in SV.A.MERCATI:
            df = SV.S.chiusi[tf].get(m)
            righe = [] if df is None else [[int(t.timestamp()), r.open, r.high, r.low, r.close]
                                           for t, r in df.tail(720 if tf == "1h" else 400).iterrows()]
            c = SV.S.correnti[tf].get(m)
            if c:
                righe.append([int(c["tempo"].timestamp()), c["open"], c["high"], c["low"], c["close"]])
            scrivi(dati, f"candele_{m}_{tf}.json", righe)
    for m in ("BTC_EUR", "ORO_EUR"):
        scrivi(dati, f"storiche_{m}.json", SV.S.candele_storiche.get(m, []))
    scrivi(dati, "info.json", {"budget": SV.leggi_json("torneo", "risultati", "budget.json"),
                               "miglioramenti": SV.leggi_json("torneo", "risultati", "miglioramenti.json"),
                               "miglioramenti2": SV.leggi_json("torneo", "risultati", "miglioramenti2.json"),
                               "contenuti": SV.leggi_json("centro", "contenuti.json")})
    # la pagina: la stessa del centro, in modalità «statica» (legge i file invece del server)
    html = open(os.path.join(QUI, "index.html"), encoding="utf-8").read()
    html = html.replace("<head>", '<head>\n<script>window.STATICO = true;</script>\n<link rel="manifest" href="manifest.json">\n'
                        '<link rel="apple-touch-icon" href="icona.png">\n<meta name="apple-mobile-web-app-capable" content="yes">\n'
                        '<meta name="theme-color" content="#0e151d">', 1)
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html)
    scrivi(out, "manifest.json", {"name": "Centro di controllo", "short_name": "Trading", "start_url": ".",
                                  "display": "standalone", "background_color": "#0e151d", "theme_color": "#0e151d",
                                  "icons": [{"src": "icona.png", "sizes": "512x512", "type": "image/png"}]})
    icona = os.path.join(QUI, "icona.png")
    if os.path.exists(icona):
        shutil.copy(icona, os.path.join(out, "icona.png"))
    app = os.path.join(QUI, "app")
    if os.path.isdir(app):      # l'app «Sfida 90» per il telefono: legge gli stessi file di dati/
        shutil.copytree(app, os.path.join(out, "app"), dirs_exist_ok=True)
    cruscotto = os.path.join(QUI, "cruscotto")
    if os.path.isdir(cruscotto):    # il cruscotto della gara (6/12/2026): ogni strategia con il perché delle sue scelte
        shutil.copytree(cruscotto, os.path.join(out, "cruscotto"), dirs_exist_ok=True)
    print(f"Sito esportato in {out}: {len(os.listdir(dati))} file di dati", flush=True)


if __name__ == "__main__":
    main()
