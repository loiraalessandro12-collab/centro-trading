"""I MOTIVI delle decisioni (6/12/2026, richiesta di Alessandro: «voglio che mi motivi il perché hai fatto ogni
operazione o perché non l'hai fatta»).

Per ogni strategia in gara, giorno per giorno, una frase che dice cosa hanno letto le regole alla chiusura
(prezzi, livelli, quante regole dicono sì) e quindi perché il peso è quello; più la condizione che farebbe cambiare
idea alla strategia. Le frasi si calcolano con gli STESSI indicatori e gli stessi parametri delle regole
(bot_definitivo/ricette.py, torneo/strategie*.py): non decidono niente, raccontano.

Uso: spiega(s, dati, W) con s = strategia dell'arena, dati = {mercato: candele giornaliere chiuse}, W = pesi decisi
dalla strategia sulle candele chiuse. Restituisce {"frasi": Series(data -> testo), "serve": testo}.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from torneo import strategie as ST
from torneo import strategie_oro as SO
from torneo import strategie_video as SV
from torneo import strategie_oro_tf as SOT
from torneo import strategie_timeframe as STF
from torneo import strategie_video_tf as SVT

NOMI = {"BTC_EUR": "bitcoin", "ORO_EUR": "l'oro", "LQQ_EUR": "il Nasdaq a leva 2", "QQQ_USD": "il Nasdaq",
        "ETH_EUR": "ether", "SOL_EUR": "solana"}
# 15/12/2026: i mercati del paniere della Tartaruga 2 (CFD, prezzi nella valuta del mercato)
NOMI_PANIERE = {"IXIC_USD": ("Nasdaq Composite", "$"), "N225_JPY": ("Nikkei", "¥"), "GDAXI_EUR": ("DAX", "€"),
                "FCHI_EUR": ("CAC 40", "€"), "AEX_EUR": ("AEX", "€"), "BFX_EUR": ("BEL 20", "€"),
                "HSI_HKD": ("Hang Seng", "HK$"), "GLD_USD": ("oro (GLD)", "$"), "SLV_USD": ("argento (SLV)", "$")}


def _n(x: float, dec: int = 0) -> str:
    """Numero all'italiana: 72.172 oppure 2,4."""
    if x is None or not np.isfinite(x):
        return "n.d."
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def _pc(x: float, dec: int = 0) -> str:
    return _n(x * 100, dec) + "%"


def _pesi(w: float) -> str:
    return _pc(abs(w))


# ----------------------------------------------------------------------------------------------- pezzi di frase
def _gauss(dati, periodo=144, molt=2.0, conferma=1) -> pd.DataFrame:
    x = ST.canale_gaussiano(dati, "BTC_EUR", periodo=periodo, molt=molt, conferma=conferma, livelli=True)
    x["c"] = dati["BTC_EUR"]["close"]
    return x


def _frase_gauss(r, conferma=1) -> str:
    c, b, sale, dentro = r["c"], r["banda_alta"], r["sale"] > 0, r["BTC_EUR"] > 0
    dist = c / b - 1
    if dentro:
        return (f"bitcoin ha chiuso a {_n(c)} €, sopra la banda alta del canale gaussiano ({_n(b)} €): "
                f"la tendenza al rialzo regge, quindi resta dentro")
    return (f"bitcoin ha chiuso a {_n(c)} €, il {_pc(abs(dist), 1)} sotto la banda alta del canale gaussiano ({_n(b)} €)"
            + (" e il filtro scende" if not sale else "") + ": "
            f"niente tendenza al rialzo, quindi resta fuori" + (" (servono 3 chiusure di fila oltre la banda)" if conferma > 1 else ""))


def _serve_gauss(r, conferma=1) -> str:
    di_fila = " per 3 giorni di fila" if conferma > 1 else ""
    if r["BTC_EUR"] > 0:
        return f"Esce se bitcoin chiude sotto {_n(r['banda_alta'])} €{di_fila}."
    return f"Rientra se bitcoin chiude sopra {_n(r['banda_alta'])} €{di_fila} con il filtro del canale in salita."


def _oro_vol(dati) -> pd.DataFrame:
    c = dati["ORO_EUR"]["close"]
    sigma = np.log(c).diff().rolling(60, min_periods=30).std() * math.sqrt(365)
    w = ST.solo_volatilita(dati, "ORO_EUR", vol_obiettivo=0.10, giorni_vol=60)["ORO_EUR"]
    return pd.DataFrame({"sigma": sigma, "w": w, "c": c})


def _frase_oro_vol(r, quota=1.0) -> str:
    q = "" if quota == 1.0 else f" (su {_pc(quota)} del capitale)"
    return (f"l'oro (a {_n(r['c'])} €) oscilla del {_pc(r['sigma'], 1)} l'anno negli ultimi 60 giorni: per restare "
            f"intorno al 10% di oscillazione ne tiene il {_pc(r['w'])}{q}")


def _insieme(dati) -> pd.DataFrame:
    pezzi, bande = [], []
    for p in (100, 144, 200):
        for k in (1.414, 2.0):
            x = ST.canale_gaussiano(dati, "BTC_EUR", periodo=p, molt=k, livelli=True)
            pezzi.append(x["BTC_EUR"])
            bande.append(x["banda_alta"].where(x["BTC_EUR"] <= 0))
    out = pd.DataFrame({"dentro": pd.concat(pezzi, axis=1).sum(axis=1),
                        "banda_min": pd.concat(bande, axis=1).min(axis=1), "c": dati["BTC_EUR"]["close"]})
    return out


def _frase_insieme(r, leva=1.0) -> str:
    k = int(round(r["dentro"]))
    peso = (round(k / 6 / 0.05) * 0.05) * leva
    l = " (con leva 1,5)" if leva != 1.0 else ""
    if k == 0:
        return f"bitcoin ha chiuso a {_n(r['c'])} €: nessuno dei 6 canali gaussiani è acceso, quindi resta fuori"
    accesi = "1 canale gaussiano su 6 è acceso" if k == 1 else f"{k} canali gaussiani su 6 sono accesi"
    return f"bitcoin ha chiuso a {_n(r['c'])} €: {accesi}, quindi tiene il {_pc(peso)} in bitcoin{l}"


def _serve_insieme(r) -> str:
    if r["dentro"] >= 6:
        return "Tutti i canali sono accesi: scende quando bitcoin perde le bande dei canali."
    return f"Il prossimo canale si accende se bitcoin chiude sopra {_n(r['banda_min'])} € con il filtro in salita."


def _donchian7(dati) -> pd.DataFrame:
    fin = (20, 30, 60, 90, 150, 250, 360)
    c = dati["BTC_EUR"]["close"]
    acc = sum((ST.donchian_insieme(dati, "BTC_EUR", finestre=(n,))["BTC_EUR"] > 0).astype(int) for n in fin)
    sigma = np.log(c).diff().rolling(90, min_periods=45).std() * math.sqrt(365)
    return pd.DataFrame({"acc": acc, "sigma": sigma, "c": c, "max20": c.rolling(20).max()})


def _frase_donchian7(r) -> str:
    k = int(r["acc"])
    if k == 0:
        return (f"bitcoin ha chiuso a {_n(r['c'])} €: nessuno dei 7 canali di Donchian è acceso (servirebbe un "
                f"nuovo massimo), quindi la metà bitcoin resta in euro")
    return (f"bitcoin ha chiuso a {_n(r['c'])} €: {k} canali di Donchian su 7 sono accesi; con l'oscillazione al "
            f"{_pc(r['sigma'])} l'anno ogni canale vale poco, così il rischio resta basso")


def _media(dati, m, n) -> pd.DataFrame:
    c = dati[m]["close"]
    return pd.DataFrame({"c": c, "m": c.rolling(n, min_periods=n).mean(), "c90": c.shift(90)})


def _voto_oro(dati) -> pd.DataFrame:
    r = SO.classiche(dati, "ORO_EUR")
    df = pd.DataFrame(r)
    df["c"] = dati["ORO_EUR"]["close"]
    return df


def _frase_voto(r) -> str:
    nomi = [k for k in r.index if k != "c"]
    su = [k for k in nomi if r[k] > 0]
    giu = [k for k in nomi if r[k] < 0]
    v = sum(float(r[k]) for k in nomi) / len(nomi)
    pre = f"sull'oro (a {_n(r['c'])} €) "
    if len(giu) == len(nomi):
        t = pre + "tutte e 5 le regole di tendenza dicono ribasso"
    elif len(su) == len(nomi):
        t = pre + "tutte e 5 le regole di tendenza dicono rialzo"
    else:
        parti = []
        if su:
            parti.append(f"{len(su)} su 5 dicono rialzo ({', '.join(su)})")
        if giu:
            parti.append(f"{len(giu)} ribasso ({', '.join(giu)})")
        neutre = len(nomi) - len(su) - len(giu)
        if neutre:
            parti.append(f"{neutre} neutre")
        t = pre + "le regole di tendenza: " + ", ".join(parti)
    return t + f": voto {_n(v, 1).replace('-', '−')}"


def _rotture(dati, m) -> pd.DataFrame:
    d = dati[m]
    return pd.DataFrame({"c": d["close"], "hi20": d["high"].rolling(20).max().shift(),
                         "lo20": d["low"].rolling(20).min().shift(), "lo10": d["low"].rolling(10).min().shift(),
                         "hi10": d["high"].rolling(10).max().shift(),
                         "e200": d["close"].ewm(span=200, adjust=False).mean()})


def _frase_rotture(r, w, m, regola, lati) -> str:
    nome = NOMI.get(m, m)
    c = r["c"]
    if w > 0:
        uscita = r["lo10"] if regola == "turtle" else r["lo20"]
        return (f"{nome} ha chiuso a {_n(c)} €: è in posizione long dopo la rottura del massimo di 20 giorni; "
                f"resta finché non chiude sotto {_n(uscita)} € (minimo di {10 if regola == 'turtle' else 20} giorni) o sullo stop")
    if w < 0:
        uscita = r["hi10"] if regola == "turtle" else r["hi20"]
        return (f"{nome} ha chiuso a {_n(c)} €: è short dopo la rottura del minimo di 20 giorni; esce sopra {_n(uscita)} € o sullo stop")
    t = f"{nome} ha chiuso a {_n(c)} €, sotto il massimo degli ultimi 20 giorni ({_n(r['hi20'])} €)"
    if regola == "donchian":
        t += f"; media a 200 giorni a {_n(r['e200'])} € ({'sopra' if c > r['e200'] else 'sotto'})"
    if "S" in lati:
        t += f"; per lo short servirebbe una chiusura sotto {_n(r['lo20'])} €"
    return t + ": nessuna rottura, quindi resta fuori"


def _serve_rotture(r, w, m, regola, lati) -> str:
    nome = NOMI.get(m, m)
    if w > 0:
        return f"Esce se {nome} chiude sotto {_n(r['lo10'] if regola == 'turtle' else r['lo20'])} € o tocca lo stop."
    if w < 0:
        return f"Chiude lo short se {nome} chiude sopra {_n(r['hi10'] if regola == 'turtle' else r['hi20'])} € o tocca lo stop."
    t = f"Compra se {nome} chiude sopra {_n(r['hi20'])} €"
    if regola == "donchian":
        t += f" restando sopra la media a 200 giorni ({_n(r['e200'])} €)"
    if "S" in lati:
        t += f"; va short sotto {_n(r['lo20'])} €" + (" sotto la media" if regola == "donchian" else "")
    return t + "."


def _nasdaq(dati, idx) -> pd.DataFrame:
    s = dati["QQQ_USD"]["close"].astype(float)
    m = s.rolling(150, min_periods=150).mean()
    df = pd.DataFrame({"q": s, "m": m})
    return df.reindex(df.index.union(idx)).ffill().reindex(idx)


def _frase_nasdaq(r) -> str:
    if not np.isfinite(r["m"]):
        return "media del Nasdaq non ancora pronta"
    sopra = r["q"] > r["m"]
    return (f"il Nasdaq (QQQ) ha chiuso a {_n(r['q'], 2)} $, {'sopra' if sopra else 'sotto'} la media a 150 giorni "
            f"({_n(r['m'], 2)} $): " + ("ETF a leva 2 (LQQ)" if sopra else "niente Nasdaq, soldi in liquidità all'€STR"))


def _serve_nasdaq(r) -> str:
    if r["q"] > r["m"]:
        return f"Vende l'ETF se il Nasdaq chiude sotto {_n(r['m'], 2)} $ (media a 150 giorni)."
    return f"Compra l'ETF a leva 2 se il Nasdaq chiude sopra {_n(r['m'], 2)} $ (media a 150 giorni)."


# ------------------------------------------------ 15/12/2026: pezzi di frase delle candidate entrate fuori concorso
def _spiega_nasdaq_vol(dati, W, idx):
    """Nasdaq dosato sulla volatilità: la dose di ogni mese viene dall'oscillazione del QQQ a fine mese."""
    s = dati["QQQ_USD"]["close"].astype(float)
    vol = s.pct_change().rolling(21, min_periods=21).std() * np.sqrt(252)
    fine = vol.resample("ME").last()
    giorno = s.index.to_series().resample("ME").last()        # l'ultimo giorno di borsa del mese
    M = pd.DataFrame({"vol": fine, "giorno": giorno})
    M = M.reindex(M.index.union(idx)).ffill().reindex(idx)
    w = W["LQQ_EUR"].reindex(idx).fillna(0.0)
    frasi = []
    for i in range(len(idx)):
        r = M.iloc[i]
        if not np.isfinite(r["vol"]):
            frasi.append("oscillazione del Nasdaq non ancora misurabile: liquidità")
            continue
        esp = min(0.20 / r["vol"], 2.0)
        frasi.append(f"il {pd.Timestamp(r['giorno']).strftime('%d/%m')} il Nasdaq (QQQ) oscillava del {_pc(r['vol'], 1)} "
                     f"l'anno sugli ultimi 21 giorni di borsa: 0,20 diviso {_n(r['vol'], 3)} = {_n(esp, 2)} volte il Nasdaq, "
                     f"cioè il {_pc(w.iloc[i])} nell'ETF a leva 2 (LQQ) e il resto in liquidità all'€STR")
    v = float(vol.dropna().iloc[-1]) if vol.notna().any() else float("nan")
    oggi = min(0.20 / v, 2.0) / 2 if np.isfinite(v) and v > 0 else float("nan")
    serve = (f"La dose cambia solo dopo l'ultimo giorno di borsa del mese. Con l'oscillazione di oggi ({_pc(v, 1)} l'anno "
             f"sugli ultimi 21 giorni) il mese prossimo l'ETF sarebbe al {_pc(oggi)}; arriva al 100% solo se "
             f"l'oscillazione scende al 10% o meno.")
    return frasi, serve


def _spiega_ribassi(dati, idx):
    x = SV.stato_filtro_piu_ribassi(dati)
    gruppo = (x["ribasso"] != x["ribasso"].shift()).cumsum()       # il ribasso in corso: da quando e a che prezzo
    x["dal"] = x.index.to_series().groupby(gruppo).transform("first")
    x["rsi_dal"] = x["rsi2"].groupby(gruppo).transform("first")
    x["c_dal"] = x["c"].groupby(gruppo).transform("first")
    x = x.reindex(x.index.union(idx)).ffill().reindex(idx)
    frasi = []
    for _, r in x.iterrows():
        if not np.isfinite(r["m150"]):
            frasi.append("media del Nasdaq non ancora pronta")
            continue
        base = f"il Nasdaq (QQQ) ha chiuso a {_n(r['q'], 2)} $, {'sopra' if r['acceso'] else 'sotto'} la media a 150 giorni ({_n(r['m150'], 2)} $)"
        if r["acceso"]:
            frasi.append(base + ": tutto nell'ETF a leva 2 (LQQ)")
        elif r["ribasso"]:
            frasi.append(base + f", ma LQQ è in un ribasso breve dal {pd.Timestamp(r['dal']):%d/%m} (RSI a 2 giorni "
                         f"{_n(r['rsi_dal'])}, sotto 20, alla chiusura di {_n(r['c_dal'], 2)} €; oggi {_n(r['rsi2'])}): "
                         f"ETF a leva 2 fino alla prima chiusura sopra la media a 5 giorni ({_n(r['m5'], 2)} €)")
        else:
            frasi.append(base + f" e nessun ribasso breve da comprare (RSI a 2 giorni di LQQ {_n(r['rsi2'])}, serve sotto 20): "
                         "soldi in liquidità all'€STR")
    r = x.iloc[-1]
    if r["acceso"]:
        serve = (f"Se il Nasdaq chiude sotto {_n(r['m150'], 2)} $ (media a 150 giorni) vende l'ETF, salvo un ribasso breve "
                 f"in corso su LQQ.")
    elif r["ribasso"]:
        serve = (f"Vende l'ETF alla prima chiusura di LQQ sopra la media a 5 giorni ({_n(r['m5'], 2)} €), a meno che il "
                 f"Nasdaq torni sopra {_n(r['m150'], 2)} $.")
    else:
        serve = (f"Compra l'ETF se il Nasdaq chiude sopra {_n(r['m150'], 2)} $ (media a 150 giorni), oppure per un ribasso "
                 f"breve se l'RSI a 2 giorni di LQQ scende sotto 20.")
    return frasi, serve


def _frase_mayer_stop(r) -> str:
    if not r["base"]:
        perche = (f"in bolla (multiplo di Mayer {_n(r['mult'], 2)}, limite 2,4)" if r["c"] > r["m150"] else
                  f"sotto la media a 150 giorni ({_n(r['m150'])} €)")
        return f"bitcoin ha chiuso a {_n(r['c'])} €, {perche}: fuori, in liquidità"
    if r["fermo"]:
        return (f"bitcoin a {_n(r['c'])} € è sopra la media a 150 giorni e fuori dalle bolle, ma lo stop l'ha fatto uscire: "
                f"rientra solo sopra {_n(r['alto20'])} € (massimo delle 20 chiusure prima); intanto liquidità")
    return (f"bitcoin ha chiuso a {_n(r['c'])} €, sopra la media a 150 giorni e fuori dalle bolle: dentro; lo stop è a "
            f"{_n(r['stop'])} € (chiusura più alta dall'entrata, {_n(r['picco'])} €, meno 4 volte l'oscillazione media)")


def _serve_mayer_stop(r) -> str:
    if not r["base"]:
        return (f"Rientra quando bitcoin chiude sopra la media a 150 giorni (oggi {_n(r['m150'])} €) restando sotto 2,4 "
                "volte la media a 200 giorni.")
    if r["fermo"]:
        return f"Rientra se bitcoin chiude sopra {_n(r['alto20'])} € (massimo delle 20 chiusure prima) con la base ancora accesa."
    return (f"Esce se bitcoin chiude sotto {_n(r['stop'])} € (stop che segue il prezzo), sotto la media a 150 giorni o "
            "sopra 2,4 volte la media a 200 giorni.")


def _frase_chandelier(r) -> str:
    if not np.isfinite(r["e200"]) or not np.isfinite(r["hi20"]):
        return "livelli di ether non ancora pronti"
    if r["pos"] > 0:
        return (f"ether ha chiuso a {_n(r['c'])} €: dentro; esce sotto {_n(r['stop'])} € (stop iniziale) o sotto "
                f"{_n(r['chandelier'])} € (Chandelier: massimo di 22 giorni meno 3 oscillazioni medie)")
    sopra = r["c"] > r["e200"]
    return (f"ether ha chiuso a {_n(r['c'])} €, {'sopra' if sopra else 'sotto'} la media esponenziale a 200 "
            f"({_n(r['e200'])} €); massimo delle 20 candele prima {_n(r['hi20'])} €: fuori, in euro")


def _serve_chandelier(r) -> str:
    if r["pos"] > 0:
        return f"Esce se ether chiude sotto {_n(max(r['stop'], r['chandelier']))} € (il più alto fra stop iniziale e Chandelier)."
    return (f"Compra se ether chiude sopra {_n(max(r['hi20'], r['e200']))} € (massimo delle 20 candele prima e media "
            "esponenziale a 200).")


def _spiega_tartaruga(dati, W, idx):
    stati = {}
    for m in SV.PANIERE_INDICI + SV.PANIERE_METALLI:
        if m not in dati:
            continue
        x = SV.stato_tartaruga2(dati[m]["close"].astype(float))
        gruppo = ((x["unita"] > 0) != (x["unita"].shift() > 0)).cumsum()    # da quando è dentro
        x["dal"] = x.index.to_series().groupby(gruppo).transform("first")
        stati[m] = x.reindex(x.index.union(idx)).ffill().reindex(idx)
    frasi = []
    for i, t in enumerate(idx):
        dentro, vicino = [], None
        for m, x in stati.items():
            r = x.iloc[i]
            nome, val = NOMI_PANIERE[m]
            if r["unita"] > 0 and W[m].reindex(idx).iloc[i] > 0:
                dentro.append(f"{nome} ({int(r['unita'])} unità dal {pd.Timestamp(r['dal']):%d/%m}, stop {_n(r['stop'])} {val})")
            elif np.isfinite(r["alto55"]) and r["c"] > 0:
                d = r["alto55"] / r["c"] - 1
                if vicino is None or d < vicino[1]:
                    vicino = (nome, d)
        if dentro:
            t_ = "dentro su " + ", ".join(dentro)
        else:
            t_ = "nessun mercato sopra il massimo di 55 giorni: tutto in liquidità all'€STR"
        if vicino:
            t_ += f"; il più vicino a entrare è {vicino[0]} (manca il {_pc(max(vicino[1], 0), 1)} al massimo di 55 giorni)"
        frasi.append(t_)
    serve = ("Entra su un mercato quando chiude sopra il massimo delle 55 chiusure prima; aggiunge un'unità ogni mezzo N di "
             "salita (fino a 4); esce sotto il minimo delle 20 chiusure prima o allo stop a 2N.")
    return frasi, serve


# ------------------------------------------------------------------------------------------- strategia per strategia
def _cap(t: str) -> str:
    return t[:1].upper() + t[1:] if t else t


def spiega(s: dict, dati: dict, W: pd.DataFrame) -> dict:
    sid = s["id"]
    chiusa = dati[s["mercati"][0]].index[-1]      # solo i giorni già chiusi: la candela in corso non ha deciso niente
    W = W.loc[:chiusa]
    idx = W.index
    frasi, serve = [], ""

    def riga(df):
        return df.reindex(idx).ffill()

    if sid in ("p1", "p1c", "p2", "p3", "p3_30", "p3_neutra", "mix_oro", "mix_voto", "p5"):
        conf = 3 if sid == "p1c" else 1
        G = riga(_gauss(dati, conferma=conf))
        fg = [_frase_gauss(r, conf) for _, r in G.iterrows()]
        serve = _serve_gauss(G.iloc[-1], conf)
        if sid in ("p1", "p1c"):
            frasi = fg
        elif sid == "p5":
            nomi = [c for c in W.columns]
            frasi = []
            for i, t in enumerate(idx):
                tenute = [m.replace("_EUR", "") for m in nomi if W.loc[t, m] > 0]
                if G.iloc[i]["BTC_EUR"] <= 0:
                    frasi.append(fg[i] + "; senza tendenza su bitcoin il profilo non compra monete")
                elif tenute:
                    frasi.append(fg[i] + f"; tiene {', '.join(tenute)}: le più salite in 14 giorni fra le 20 più scambiate (scelte la domenica)")
                else:
                    frasi.append(fg[i] + "; la scelta delle monete si fa la domenica")
        else:
            O = riga(_oro_vol(dati))
            if sid == "p2":
                frasi = [fg[i] + ("; con bitcoin fuori, " + _frase_oro_vol(O.iloc[i]) + " del resto" if G.iloc[i]["BTC_EUR"] <= 0 else "")
                         for i in range(len(idx))]
            elif sid in ("p3", "p3_neutra", "p3_30"):
                q = 0.5 if sid != "p3_30" else 0.15
                pre = "metà bitcoin: " if sid != "p3_30" else "il 70% resta in liquidità all'€STR; sul 15% bitcoin: "
                mezzo = "; metà oro: " if sid != "p3_30" else "; sul 15% oro: "
                frasi = [pre + fg[i] + mezzo + _frase_oro_vol(O.iloc[i], q) for i in range(len(idx))]
                if sid == "p3_neutra":
                    frasi = [f + " (ribilancia solo oltre 20 punti)" for f in frasi]
            else:   # mix_oro, mix_voto
                V = riga(_voto_oro(dati))
                frasi = [f"metà bitcoin: {fg[i]}; metà oro: {_frase_voto(V.iloc[i])}" for i in range(len(idx))]
    elif sid in ("p1i", "p6"):
        I = riga(_insieme(dati))
        frasi = [_frase_insieme(r, 1.5 if sid == "p6" else 1.0) for _, r in I.iterrows()]
        serve = _serve_insieme(I.iloc[-1])
    elif sid == "p4":
        D = riga(_donchian7(dati))
        O = riga(_oro_vol(dati))
        frasi = [f"metà bitcoin: {_frase_donchian7(D.iloc[i])}; metà oro: {_frase_oro_vol(O.iloc[i], 0.5)}" for i in range(len(idx))]
        r = D.iloc[-1]
        serve = (f"Il primo canale di Donchian si accende se bitcoin chiude al massimo degli ultimi 20 giorni "
                 f"({_n(r['max20'])} €).") if r["acc"] == 0 else "Altri canali si accendono con nuovi massimi; si spengono sotto il centro del canale."
    elif sid in ("sma200", "vecchio"):
        M = riga(_media(dati, "BTC_EUR", 200))
        for _, r in M.iterrows():
            sopra = r["c"] > r["m"]
            t = f"bitcoin ha chiuso a {_n(r['c'])} €, {'sopra' if sopra else 'sotto'} la media a 200 giorni ({_n(r['m'])} €)"
            if sid == "vecchio":
                t += f" e {'sopra' if r['c'] > r['c90'] else 'sotto'} il prezzo di 90 giorni fa ({_n(r['c90'])} €)"
                sopra = sopra and r["c"] > r["c90"]
            frasi.append(t + (": resta dentro" if sopra else ": resta fuori"))
        r = M.iloc[-1]
        serve = f"Rientra se bitcoin chiude sopra {_n(r['m'])} €" + (f" e sopra {_n(r['c90'])} €." if sid == "vecchio" else ".")
        if W["BTC_EUR"].iloc[-1] > 0:
            serve = f"Esce se bitcoin chiude sotto {_n(r['m'])} €" + (f" o sotto {_n(r['c90'])} €." if sid == "vecchio" else ".")
    elif sid in ("btc", "oro"):
        frasi = ["compra e tieni: nessuna decisione, è il metro di paragone"] * len(idx)
        serve = "Non cambia mai: serve a vedere se le strategie fanno meglio del semplice tenere."
    elif sid == "mista":
        frasi = ["metà bitcoin e metà oro tenuti: si ribilancia solo se un peso si sposta di oltre 5 punti"] * len(idx)
        serve = "Ribilancia quando bitcoin o oro si allontanano di oltre 5 punti dal 50%."
    elif sid == "oro_dosato":
        O = riga(_oro_vol(dati))
        frasi = [_frase_oro_vol(r) for _, r in O.iterrows()]
        serve = "Il peso cambia da solo con l'oscillazione dell'oro (ordine solo oltre 5 punti)."
    elif sid == "oro_nucleo":
        V = riga(_voto_oro(dati))
        frasi = [f"70% oro sempre tenuto; per il resto {_frase_voto(r)}" for _, r in V.iterrows()]
        serve = "Sale verso il 100% se più regole di tendenza sull'oro girano al rialzo; scende fino al 40% se girano al ribasso."
    elif sid == "nasdaq2":
        N = _nasdaq(dati, idx)
        frasi = [_frase_nasdaq(r) for _, r in N.iterrows()]
        serve = _serve_nasdaq(N.iloc[-1])
    elif sid in ("v_turtle", "v_donchian", "v_turtle_ls", "v_oro_rotture", "v_turtle_leva", "v_turtle_sol"):
        m = "ORO_EUR" if sid == "v_oro_rotture" else "SOL_EUR" if sid == "v_turtle_sol" else "BTC_EUR"
        regola = "donchian" if sid in ("v_donchian", "v_oro_rotture") else "turtle"
        lati = "LS" if sid in ("v_turtle_ls", "v_oro_rotture") else "L"
        R = riga(_rotture(dati, m))
        w = W[m].reindex(idx).fillna(0.0)
        frasi = [_frase_rotture(R.iloc[i], w.iloc[i], m, regola, lati) for i in range(len(idx))]
        if sid == "v_turtle_leva":
            frasi = [f + " (con leva 1,5)" for f in frasi]
        serve = _serve_rotture(R.iloc[-1], w.iloc[-1], m, regola, lati)
    elif sid == "btc_mayer":
        c = dati["BTC_EUR"]["close"]
        M = riga(pd.DataFrame({"c": c, "m": c.rolling(150, min_periods=150).mean(),
                               "m200": c.rolling(200, min_periods=200).mean()}))
        for _, r in M.iterrows():
            sopra = r["c"] > r["m"]
            mult = r["c"] / r["m200"] if r["m200"] and np.isfinite(r["m200"]) else float("nan")
            bolla = bool(np.isfinite(mult) and mult >= 2.4)
            t = (f"bitcoin ha chiuso a {_n(r['c'])} €, {'sopra' if sopra else 'sotto'} la media a 150 giorni "
                 f"({_n(r['m'])} €), multiplo di Mayer {_n(mult, 2)}")
            frasi.append(t + (": fuori, è in bolla (multiplo 2,4 o più)" if bolla else
                              (": dentro" if sopra else ": fuori, in liquidità")))
        r = M.iloc[-1]
        if W["BTC_EUR"].iloc[-1] > 0:
            serve = (f"Esce se bitcoin chiude sotto {_n(r['m'])} € (media a 150 giorni) o sopra "
                     f"{_n(2.4 * r['m200'])} € (2,4 volte la media a 200 giorni: bolla).")
        else:
            serve = (f"Rientra se bitcoin chiude sopra {_n(r['m'])} € (media a 150 giorni) restando sotto "
                     f"{_n(2.4 * r['m200'])} € (2,4 volte la media a 200 giorni).")
    elif sid == "v_nasdaq_oro":
        N = _nasdaq(dati, idx)
        frasi = [f"metà oro sempre tenuto; metà Nasdaq: {_frase_nasdaq(r)}" for _, r in N.iterrows()]
        serve = _serve_nasdaq(N.iloc[-1])
    # ------------------------------------------------ 15/12/2026: le candidate entrate fuori concorso
    elif sid == "v_nasdaq_vol":
        frasi, serve = _spiega_nasdaq_vol(dati, W, idx)
    elif sid == "v_nasdaq_ribassi":
        frasi, serve = _spiega_ribassi(dati, idx)
    elif sid == "v_btc_mayer_stop":
        x = riga(SV.stato_mayer_con_stop(dati))
        frasi = [_frase_mayer_stop(r) for _, r in x.iterrows()]
        serve = _serve_mayer_stop(x.iloc[-1])
    elif sid == "v_eth_chandelier":
        x = riga(SV.stato_donchian_chandelier(dati))
        frasi = [_frase_chandelier(r) for _, r in x.iterrows()]
        serve = _serve_chandelier(x.iloc[-1])
    elif sid == "v_miscela_m2":
        c = dati["BTC_EUR"]["close"].astype(float)
        x = riga(pd.DataFrame({"c": c, "m": c.rolling(150, min_periods=150).mean(),
                               "m200": c.rolling(200, min_periods=200).mean()}))
        N = _nasdaq(dati, idx)
        for i in range(len(idx)):
            r, q = x.iloc[i], N.iloc[i]
            mult = r["c"] / r["m200"] if np.isfinite(r["m200"]) and r["m200"] else float("nan")
            btc_si = bool(r["c"] > r["m"] and np.isfinite(mult) and mult < 2.4)
            frasi.append(f"15,78% a bitcoin senza le bolle: bitcoin {_n(r['c'])} €, media a 150 giorni {_n(r['m'])} €, "
                         f"multiplo di Mayer {_n(mult, 2)}: {'dentro' if btc_si else 'fuori'}; 27,95% al Nasdaq ×2: "
                         f"{_frase_nasdaq(q)}; il resto (anche il 56,27% della banda di rumore) in liquidità all'€STR")
        r = x.iloc[-1]
        serve = (f"Bitcoin: dentro se chiude sopra {_n(r['m'])} € e sotto {_n(2.4 * r['m200'])} €, fuori altrimenti. "
                 + _serve_nasdaq(N.iloc[-1]))
    elif sid == "v_tartaruga_paniere":
        frasi, serve = _spiega_tartaruga(dati, W, idx)
    elif sid in SOT.PER_ID:                       # oro a 1 ora, 4 ore e 1 giorno (torneo/strategie_oro_tf.py)
        frasi, serve = SOT.spiega(sid, dati, idx)
    elif sid == "v_donchian_4h":                 # bitcoin a 4 ore (torneo/strategie_timeframe.py)
        frasi, serve = STF.spiega(dati, idx)
    elif sid in SVT.PER_ID:                       # regole dei video su più timeframe (torneo/strategie_video_tf.py)
        frasi, serve = SVT.spiega(sid, dati, idx)
    if not frasi:
        frasi = ["regola senza spiegazione automatica"] * len(idx)
    return {"frasi": pd.Series([_cap(f) for f in frasi], index=idx), "serve": serve}


def _cosa(o: dict) -> str:
    m = o["mercato"]
    nome = {"BTC_EUR": "bitcoin", "ORO_EUR": "oro", "LQQ_EUR": "ETF Nasdaq ×2", "LIQ": "liquidità", "ETH_EUR": "ether",
            **{k: v[0] + " (CFD)" for k, v in NOMI_PANIERE.items()}}.get(m, m.replace("_EUR", ""))
    prima, dopo = o["peso_prima"], o["peso_dopo"]
    if m == "LIQ":
        return (f"Mette il {_pesi(dopo)} in liquidità all'€STR" if abs(dopo) > abs(prima)
                else f"Toglie dalla liquidità ({_pesi(prima)} → {_pesi(dopo)})")
    if abs(dopo) < 1e-9:
        return f"Chiude {nome} ({_pesi(prima)} → 0)"
    if abs(prima) < 1e-9:
        return ("Va short su " if dopo < 0 else "Compra ") + f"{nome} (0 → {_pesi(dopo)})"
    if (prima > 0) != (dopo > 0):
        return f"Gira {nome} da {'long' if prima > 0 else 'short'} a {'long' if dopo > 0 else 'short'}"
    return ("Aumenta " if abs(dopo) > abs(prima) else "Riduce ") + f"{nome} ({_pesi(prima)} → {_pesi(dopo)})"


def racconto(s: dict, dati: dict, W: pd.DataFrame, ordini: list, giorni: int = 60) -> dict:
    """Riassunto per la pagina: motivo di ogni ordine, giorni con e senza operazioni, condizione per cambiare.
    W: pesi decisi sulle candele chiuse, già tagliati alla finestra dal vivo (prima riga = decisione eseguita il
    primo giorno). ordini: registro del motore (tempo = candela in cui l'ordine è eseguito, in secondi)."""
    sp = spiega(s, dati, W)
    frasi = sp["frasi"]
    # la decisione presa alla chiusura del giorno t si esegue all'apertura della candela dopo
    dec = list(frasi.index)           # i giorni chiusi: a ognuno la strategia ha deciso (anche di non fare niente)
    dec_tempo = {int(pd.Timestamp(W.index[i + 1]).timestamp()): W.index[i] for i in range(len(W.index) - 1)}
    per_giorno: dict = {}
    for o in ordini:
        t = dec_tempo.get(int(o["tempo"]))
        o["motivo"] = (frasi.get(t, "") if t is not None else "")
        o["cosa"] = _cosa(o)
        if t is not None:
            per_giorno.setdefault(t, []).append(o["cosa"])
    giornale = []
    for t in dec[-giorni:]:
        giornale.append({"t": int(pd.Timestamp(t).timestamp()), "ordini": per_giorno.get(t, []),
                         "motivo": frasi.get(t, "")})
    con = sum(1 for t in dec if t in per_giorno)
    return {"adesso": frasi.iloc[-1] if len(frasi) else "", "deciso_il": int(pd.Timestamp(dec[-1]).timestamp()) if dec else None,
            "serve": sp["serve"], "decisioni": len(dec), "con_ordine": con, "senza_ordine": len(dec) - con,
            "giornale": giornale[::-1]}
