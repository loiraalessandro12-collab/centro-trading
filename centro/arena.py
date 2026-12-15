"""L'ARENA del centro di controllo: tutte le strategie girano insieme, con soldi finti, sugli stessi
prezzi pubblici di Kraken. Stesse regole del torneo: decisione alla chiusura della candela,
esecuzione all'apertura della successiva, commissioni e slittamento, ordine minimo 5 euro.

Due cose diverse, da non confondere:
- STORICO: la strategia provata sul passato (dal 2018, o dal 2021 per quelle a 1 ora);
- DAL VIVO: la strategia che gira da oggi in avanti, sui prezzi veri di ogni minuto.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

QUI = os.path.dirname(os.path.abspath(__file__))
RADICE = os.path.dirname(QUI)
sys.path.insert(0, RADICE)

from bot_definitivo import ricette as R  # noqa: E402
from torneo import strategie as ST  # noqa: E402
from torneo import strategie_oro as SO  # noqa: E402
from torneo import strategie_ricerca as SR  # noqa: E402
from torneo import strategie_video as SV  # noqa: E402
from torneo import strategie_oro_tf as SOT  # noqa: E402
from torneo import strategie_timeframe as STF  # noqa: E402
from torneo import strategie_video_tf as SVT  # noqa: E402
from torneo.motore import Costi, simula  # noqa: E402
from centro import motivi as MOT  # noqa: E402

MERCATI = {"BTC_EUR": "BTC/EUR", "ETH_EUR": "ETH/EUR", "SOL_EUR": "SOL/EUR", "ORO_EUR": "PAXG/EUR"}
NOMI_MERCATI = {"BTC_EUR": "Bitcoin", "ETH_EUR": "Ether", "SOL_EUR": "Solana", "ORO_EUR": "Oro (PAXG)",
                "LQQ_EUR": "Nasdaq 100 a leva 2 (ETF LQQ)", "QQQ_USD": "Nasdaq 100 in dollari (QQQ, solo segnale)",
                # 15/12/2026: il paniere della Tartaruga 2 (indici e metalli come CFD, prezzi nella valuta del mercato)
                "IXIC_USD": "Nasdaq Composite (CFD)", "N225_JPY": "Nikkei 225 (CFD)", "GDAXI_EUR": "DAX (CFD)",
                "FCHI_EUR": "CAC 40 (CFD)", "AEX_EUR": "AEX (CFD)", "BFX_EUR": "BEL 20 (CFD)", "HSI_HKD": "Hang Seng (CFD)",
                "GLD_USD": "Oro (CFD, prezzo di GLD)", "SLV_USD": "Argento (CFD, prezzo di SLV)"}
# mercati da Yahoo (ETF, indici): candele giornaliere a borsa chiusa, scaricate dal centro (server.aggiorna_yahoo).
# CHIUSURA_UTC = ora UTC dopo cui la candela del giorno è chiusa (con un'ora di margine per l'ora legale).
MERCATI_YAHOO = {"LQQ_EUR": "LQQ.PA", "QQQ_USD": "QQQ",
                 "IXIC_USD": "^IXIC", "N225_JPY": "^N225", "GDAXI_EUR": "^GDAXI", "FCHI_EUR": "^FCHI", "AEX_EUR": "^AEX",
                 "BFX_EUR": "^BFX", "HSI_HKD": "^HSI", "GLD_USD": "GLD", "SLV_USD": "SLV"}
CHIUSURA_UTC = {"LQQ.PA": 17, "QQQ": 22, "^IXIC": 22, "^N225": 7, "^GDAXI": 17, "^FCHI": 17, "^AEX": 17, "^BFX": 17,
                "^HSI": 9, "GLD": 22, "SLV": 22}
COSTI_ETF = Costi(commissione=0.001, slittamento=0.0005, minimo_ordine_eur=5.0)
# monete per il profilo 5 (solo candele giornaliere; il server tiene quelle che Kraken quota in euro)
ALT = ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "DOT", "LTC", "LINK", "AVAX", "ATOM", "XLM", "ETC", "UNI", "FIL",
       "ALGO", "AAVE", "NEAR", "ICP", "TRX", "SHIB", "PEPE", "SUI", "APT", "ARB", "OP", "INJ", "SEI", "RENDER", "IMX",
       "GRT", "SAND", "MANA", "AXS", "CRV", "SNX", "LDO", "FET", "TIA", "WIF", "BONK", "HBAR", "XTZ", "EOS", "BCH",
       "POL", "ENA", "ONDO", "TAO", "JUP"]
MERCATI_ALT = {f"{m}_EUR": f"{m}/EUR" for m in ALT}
COMMISSIONE = 0.004
SLITTAMENTO = {"BTC_EUR": 0.0005, "ETH_EUR": 0.0005, "SOL_EUR": 0.001, "ORO_EUR": 0.0015}


# oro con un CFD (long e short): spread e slittamento 0,012% per lato; finanziamento notturno long 6% e
# short 1% all'anno (torneo dell'oro del 2026-11-06, ricerca/oro_mercato_2026-11.md)
COSTI_CFD_ORO = {"ORO_EUR": Costi(commissione=0.0, slittamento=0.00012, fin_long_annuo=0.06, fin_short_annuo=0.01)}
# 15/12/2026: costi della prova della Tartaruga 2 sul paniere (torneo/ricerca/2026-12-11_tartaruga_paniere.py): indici
# come CFD 0,02% per lato e finanziamento 5% l'anno da long (banco.costi_per); oro e argento come CFD 0,03% e 5%.
COSTI_PANIERE = {**{m: Costi(commissione=0.0, slittamento=0.0002, fin_long_annuo=0.05, fin_short_annuo=0.01)
                    for m in SV.PANIERE_INDICI},
                 **{m: Costi(commissione=0.0, slittamento=0.0003, fin_long_annuo=0.05, fin_short_annuo=0.01)
                    for m in SV.PANIERE_METALLI},
                 "LIQ": Costi(commissione=0.0, slittamento=0.0)}
SENZA_COSTI = Costi(commissione=0.0, slittamento=0.0)


def rinvia_alle_sedute(W: pd.DataFrame, dati: dict, liq_resto: bool = True) -> pd.DataFrame:
    """15/12/2026, difetto trovato da A5 la notte del 10/12 (ricerca/notte_2026-12-10/a5_storia_lunga/RISULTATI.md,
    «Cosa resta» punto 5) e verificato con i numeri il 15/12. Un mercato di borsa (ETF, indice: MERCATI_YAHOO) non ha
    candele nel fine settimana e nelle feste. Sul calendario di un mercato che si scambia sempre (oro PAXG, bitcoin) la
    sua candela del sabato era una copia di quella del venerdì: la decisione presa la sera del venerdì (chiusura
    americana delle 22) veniva eseguita al prezzo d'apertura del venerdì mattina, un'occhiata al futuro. Qui una
    decisione presa la sera prima di un giorno senza seduta aspetta la prima seduta vera (dal vivo: aspetta che la
    candela del giorno sia chiusa e scaricata, poi si esegue alla sua apertura). Vale solo per i mercati di borsa con
    un peso (il QQQ di solo segnale non conta). Di norma la liquidità è «il resto»: la parte rinviata resta in
    liquidità, così la somma dei pesi non cambia; con liq_resto=False (paniere con i CFD, liquidità fissa al 100%)
    resta com'è. Sul calendario del mercato stesso (per esempio nasdaq2 sui giorni di LQQ) non cambia niente. Dal vivo
    si applica dopo il taglio alla partenza: alla partenza non c'è niente in mano, quindi un mercato di borsa si compra
    alla sua prima seduta vera, mai sulla candela copiata."""
    borsa = [m for m in W.columns if m in MERCATI_YAHOO and m in dati and (W[m].abs() > 1e-12).any()]
    if not borsa:
        return W
    ok = pd.DataFrame({m: W.index.isin(dati[m].index) for m in borsa}, index=W.index)
    domani = ok.shift(-1).fillna(True).astype(bool)
    out = W.copy()
    out[borsa] = W[borsa].where(domani).ffill().fillna(0.0)
    if liq_resto and "LIQ" in W.columns:
        out["LIQ"] = W["LIQ"] + (W[borsa] - out[borsa]).sum(axis=1)
    return out


def costi(mercati) -> dict:
    return {m: Costi(commissione=COMMISSIONE, slittamento=SLITTAMENTO.get(m, 0.001), minimo_ordine_eur=5.0)
            for m in mercati}


def _mix(btc: pd.Series, oro: pd.Series) -> pd.DataFrame:
    """Due pezzi su calendari che possono differire di qualche giorno: li mette sulle stesse date."""
    idx = btc.index.union(oro.index)
    return pd.DataFrame({"BTC_EUR": btc.reindex(idx).ffill().fillna(0.0), "ORO_EUR": oro.reindex(idx).ffill().fillna(0.0)})


def candele_liquidita(tassi: list, fine: pd.Timestamp | None = None) -> pd.DataFrame:
    """La liquidità remunerata come «mercato»: un prezzo che cresce ogni giorno dell'€STR/365, mai sotto zero
    (un conto in euro non applica tassi negativi). tassi = [[aaaa-mm-gg, % annuo], ...] solo nei giorni di cambio."""
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in tassi}).sort_index()
    fine = fine if fine is not None else pd.Timestamp.now("UTC").tz_localize(None).normalize()
    giorni = pd.date_range(s.index[0], fine, freq="D")
    t = s.reindex(s.index.union(giorni)).ffill().reindex(giorni).clip(lower=0.0) / 100.0 / 365.0
    c = 100.0 * (1.0 + t).cumprod()
    o = c.shift(1).fillna(100.0)
    return pd.DataFrame({"open": o, "high": c, "low": o, "close": c, "volume": 0.0})


def _diluito(W: pd.DataFrame, k: float) -> pd.DataFrame:
    """Una quota k del capitale segue la strategia, il resto è liquidità all'€STR."""
    out = (W.fillna(0.0) * k).round(3)
    out["LIQ"] = 1.0 - k
    return out


def _s(id_, nome, gruppo, tf, mercati, f, origine, descrizione):
    return {"id": id_, "nome": nome, "gruppo": gruppo, "tf": tf, "mercati": mercati, "f": f,
            "origine": origine, "descrizione": descrizione}


STRATEGIE = [
    _s("p1", "Profilo 1 · tendenza su bitcoin", "profilo", "1d", ["BTC_EUR"], R.tendenza_btc,
       "Torneo: canale gaussiano dal video di Michael Automates (Signum)",
       "Bitcoin quando il canale gaussiano (144, banda 2) è in tendenza al rialzo, altrimenti euro."),
    _s("p1c", "Profilo 1+ · con conferma di 3 chiusure", "profilo", "1d", ["BTC_EUR"], R.tendenza_btc_conferma,
       "Miglioria del 2026-11-04", "Come il profilo 1, ma entra ed esce solo dopo 3 chiusure di fila."),
    _s("p1i", "Profilo 1 · insieme di 6 canali", "profilo", "1d", ["BTC_EUR"], R.tendenza_btc_insieme,
       "Video della playlist «AI» (2026-11-04)", "Media di 6 canali gaussiani vicini: meno cali nei test, in prova per confermarlo."),
    _s("p2", "Profilo 2 · dinamico, oro di riserva", "profilo", "1d", ["BTC_EUR", "ORO_EUR"], R.tendenza_btc_oro,
       "Torneo + ricerca del 2026-11-04", "Come il profilo 1; quando bitcoin è fuori, oro dosato sulla sua oscillazione (di solito 60-80%)."),
    _s("p3", "Profilo 3 · bilanciato, metà e metà", "profilo", "1d", ["BTC_EUR", "ORO_EUR"], R.meta_tendenza_meta_oro,
       "Miglioria del 2026-11-04", "Metà segue il profilo 1 su bitcoin, metà sta sull'oro dosato sulla sua oscillazione."),
    _s("p4", "Profilo 4 · prudente", "profilo", "1d", ["BTC_EUR", "ORO_EUR"], R.prudente,
       "Ricerca: Zarattini, Pagani e Barbon (2025)", "Metà con 7 canali di Donchian a volatilità obiettivo su bitcoin, metà sull'oro dosato."),
    _s("sma200", "Media a 200 giorni su bitcoin", "letteratura", "1d", ["BTC_EUR"],
       lambda d: ST.filtro_media(d, "BTC_EUR", n=200), "Letteratura (trend following)",
       "Bitcoin sopra la sua media a 200 giorni, altrimenti euro."),
    _s("vecchio", "Doppio filtro (il vecchio bot)", "letteratura", "1d", ["BTC_EUR"],
       lambda d: ST.doppio_filtro(d, "BTC_EUR", n=200, lb=90), "TRADING BOT di giugno",
       "Bitcoin se sopra la media a 200 giorni e più alto di 90 giorni fa."),
    # 2026-11-08, decisione di Alessandro («vogliamo solo il meglio delle più redditizie»): tolte dalla gara le 4
    # strategie dei video che perdono anche sugli anni passati (rsi −5%, liquidita −29%, emavwap −43%, orb −43% l'anno
    # dal 2018) e le 2 deboli sull'oro long e short (oro_voto +4,8%, oro_completa +3,9%). Il codice resta in
    # torneo/strategie.py e torneo/strategie_oro.py.
    _s("p5", "Profilo 5 · monete forti", "profilo", "1d", list(MERCATI_ALT), R.monete_forti,
       "Torneo 2 (2026-11-04)", "Ogni domenica le 5 monete più salite in 2 settimane, solo con bitcoin in tendenza. Rischio alto."),
    {**_s("p6", "Profilo 6 · insieme di canali con leva 1,5", "profilo", "1d", ["BTC_EUR"],
          lambda d: R.tendenza_btc_insieme(d) * 1.5, "Prova sulla leva (2026-11-04)",
          "Come l'insieme di 6 canali ma con leva 1,5 (contratti a leva: commissione 0,05%, finanziamento 11,6% l'anno)."),
     "costi": {"BTC_EUR": Costi(commissione=0.0005, slittamento=0.0005, fin_long_annuo=0.116)}},
    _s("btc", "Bitcoin comprato e tenuto", "confronto", "1d", ["BTC_EUR"], R.btc_tenuto, "Confronto",
       "Si compra il primo giorno e si tiene."),
    _s("mista", "Metà bitcoin e metà oro, tenuti", "confronto", "1d", ["BTC_EUR", "ORO_EUR"], R.meta_btc_meta_oro,
       "Confronto", "Metà e metà, si ribilancia solo oltre 5 punti."),
    # --- tornei dell'oro (2026-11-06 e 2026-11-07): regole fissate con dati fino al 30/10/2026, prima della
    # partenza, così i 90 giorni della prova dal vivo restano sconosciuti a tutte
    _s("oro", "Oro comprato e tenuto", "confronto", "1d", ["ORO_EUR"], lambda d: ST.compra_e_tieni(d, "ORO_EUR"),
       "Confronto", "Si compra il token PAXG il primo giorno e si tiene. Nei tornei dell'oro ha battuto tutte le regole sul guadagno."),
    _s("oro_dosato", "Oro dosato sull'oscillazione", "oro", "1d", ["ORO_EUR"],
       lambda d: ST.solo_volatilita(d, "ORO_EUR", vol_obiettivo=0.10, giorni_vol=60), "Torneo dell'oro 2 (2026-11-07)",
       "Sempre long sull'oro (PAXG), con meno soldi quando l'oro è agitato: punta a un'oscillazione del 10% "
       "all'anno. Nel torneo il miglior rapporto fra guadagno e rischio solo sull'oro."),
    _s("oro_nucleo", "Oro 70% tenuto + 30% tattica", "oro", "1d", ["ORO_EUR"],
       lambda d: SO.nucleo_e_tattica(d, "ORO_EUR", nucleo=0.7), "Torneo dell'oro 2 (2026-11-07)",
       "Il 70% sta sempre sull'oro (PAXG); il resto segue il voto di 5 regole di tendenza classiche. "
       "Va da 40% a 100% d'oro: mai short."),
    _s("mix_oro", "Metà tendenza su bitcoin + metà oro con tattica", "mix", "1d", ["BTC_EUR", "ORO_EUR"],
       lambda d: _mix(0.5 * R.tendenza_btc(d)["BTC_EUR"], 0.5 * SO.nucleo_e_tattica(d, "ORO_EUR", nucleo=0.5)["ORO_EUR"]),
       "Torneo dell'oro 2 (2026-11-07)",
       "Metà del capitale segue il profilo 1 su bitcoin; l'altra metà sta sull'oro (PAXG), dal 50 al 100% secondo "
       "il voto di 5 regole. Nel torneo +25% all'anno dal 2018 con calo massimo del 16%."),
    {**_s("mix_voto", "Metà tendenza su bitcoin + metà oro long e short", "mix", "1d", ["BTC_EUR", "ORO_EUR"],
          lambda d: _mix(0.5 * R.tendenza_btc(d)["BTC_EUR"], 0.5 * SO.voto(d, "ORO_EUR")["ORO_EUR"]),
          "Torneo dell'oro 2 (2026-11-07)",
          "Metà segue il profilo 1 su bitcoin; l'altra metà va long o short sull'oro con il voto di 5 regole (CFD). "
          "Serve a vedere dal vivo se lo short sull'oro aiuta dentro una miscela."),
     "costi": {**costi(["BTC_EUR"]), **COSTI_CFD_ORO}},
    # --- torneo dei mesi (2026-11-08, torneo/mesi.py + ricerca/mesi_positivi_2026-11.md): richiesta di Alessandro,
    # «guadagni mese su mese con un basso rischio di perdite». Regole fissate con dati fino al 30/10/2026.
    {**_s("p3_30", "Profilo 3 al 30% + liquidità all'€STR", "mesi", "1d", ["BTC_EUR", "ORO_EUR", "LIQ"],
          lambda d: _diluito(R.meta_tendenza_meta_oro(d), 0.30), "Torneo dei mesi e ricerca (2026-11-08)",
          "Il 30% del capitale segue il Profilo 3; il 70% è liquidità che matura l'€STR (oggi circa 2,4% l'anno), "
          "per esempio su un conto remunerato. Nel torneo 2020-2026: +9,5% l'anno, 66% di mesi positivi, mese "
          "peggiore −1,7%, calo massimo 4%."),
     "costi": {**costi(["BTC_EUR", "ORO_EUR"]), "LIQ": Costi(commissione=0.0, slittamento=0.0)}},
    {**_s("p3_neutra", "Profilo 3 con zona neutra", "mesi", "1d", ["BTC_EUR", "ORO_EUR"], R.meta_tendenza_meta_oro,
          "Torneo dei mesi (2026-11-08); idea della «zona neutra» dal reel di joshuaaalampour",
          "Come il Profilo 3, ma ribilancia solo quando un peso si sposta di oltre 20 punti: meno ordini piccoli e meno "
          "commissioni. Nel torneo 2020-2026: +29,1% l'anno contro +26,1% del Profilo 3, anche con costi doppi."),
     "soglia": 0.20},
    # --- ricerca di ogni notte (ricerca_giornaliera/): entrano da sole quando passano tutti i cancelli del banco.
    # Ognuna ha la sua partenza: il giorno dopo l'ultimo dato visto nella prova (i giorni prima non valgono come prova).
    {**_s("nasdaq2", "Nasdaq 100 a leva 2 con filtro di tendenza", "ricerca", "1d", ["LQQ_EUR", "LIQ", "QQQ_USD"],
          lambda d: SR.nasdaq_leva_filtro(d, n=150), "Ricerca di ogni notte (2026-11-08); Gayed e Bilello (2016)",
          "ETF europeo a leva 2 sul Nasdaq 100 (LQQ, in euro) quando il Nasdaq in dollari chiude sopra la sua media "
          "a 150 giorni di borsa, altrimenti liquidità all'€STR. Sul banco 2009-2026: +28,8% l'anno, calo massimo 42%; "
          "esame dal 2023 +36,2% l'anno. Si compra in borsa (Parigi o Milano), non su Kraken: con 100 € la "
          "commissione fissa del broker pesa."),
     "costi": {"LQQ_EUR": COSTI_ETF, "LIQ": Costi(commissione=0.0, slittamento=0.0), "QQQ_USD": Costi(commissione=0.0, slittamento=0.0)},
     "partenza": "2026-11-09"},
    {**_s("btc_mayer", "Bitcoin senza le bolle", "ricerca", "1d", ["BTC_EUR", "LIQ"],
          SR.bitcoin_senza_bolle, "Ricerca di ogni notte (2026-12-07); Mayer (2017), Gerritsen et al. (2020)",
          "Bitcoin quando chiude sopra la sua media a 150 giorni e non è in bolla (prezzo sotto 2,4 volte la media "
          "a 200 giorni, il «multiplo di Mayer»); altrimenti liquidità all'€STR. Sul banco 2015-2026 (dati Yahoo "
          "in euro): +65,5% l'anno, calo massimo 57% (bitcoin tenuto +56%, calo 83%); esame dal 2023 +23,9% l'anno "
          "(costi doppi +19,2%); batte il 100% delle casuali, Sharpe sgonfiato 0,92 con 381 prove."),
     "costi": {**costi(["BTC_EUR"]), "LIQ": Costi(commissione=0.0, slittamento=0.0)},
     "partenza": "2026-12-08"},
    # --- FUORI CONCORSO (2026-12-06, richiesta di Alessandro: più strategie da guardare, anche long e short).
    # Regole dei video provate in torneo/video_rotture.py, fissate prima della partenza (7/12/2026). Non contano per
    # il verdetto della prova di 90 giorni partita il 4/11: girano da sole, dal 7/12 in avanti.
    {**_s("v_turtle", "Tartarughe su bitcoin, solo long", "fuori concorso", "1d", ["BTC_EUR"],
          lambda d: SV.rotture(d, "BTC_EUR", "turtle", "L"), "Video del 6/12/2026 (Turtle, H_w4c63UF2c)",
          "Compra bitcoin quando chiude sopra il massimo degli ultimi 20 giorni; vende sotto il minimo degli ultimi "
          "10 giorni o se perde 2 volte l'oscillazione media (ATR). Sul passato 2018-2026 con i costi della gara: +27% "
          "l'anno, calo massimo 48%, 38% di operazioni vinte (bitcoin tenuto +22%, calo 80%)."), "partenza": "2026-12-07"},
    {**_s("v_donchian", "Rotture a 20 giorni con media 200 su bitcoin", "fuori concorso", "1d", ["BTC_EUR"],
          lambda d: SV.rotture(d, "BTC_EUR", "donchian", "L"), "Video del 6/12/2026 (TradeIQ, tSTd_kvNFGw)",
          "Compra bitcoin quando rompe il massimo di 20 giorni ed è sopra la media a 200; esce sotto il minimo di "
          "20 giorni o con lo stop a 1,5 ATR. Sul passato 2018-2026: +27% l'anno, calo massimo 46%, 38% di vinte."), "partenza": "2026-12-07"},
    {**_s("v_turtle_ls", "Tartarughe su bitcoin, long e short", "fuori concorso", "1d", ["BTC_EUR"],
          lambda d: SV.rotture(d, "BTC_EUR", "turtle", "LS"), "Video del 6/12/2026 (Turtle, versione long e short)",
          "Come le Tartarughe, ma quando bitcoin rompe il minimo di 20 giorni va anche short (contratti senza leva). "
          "Nelle prove la parte short ha sempre perso: è qui per vedere dal vivo se il long e short aiuta. Sul passato 2018-2026: +11% l'anno, calo massimo 70%."),
     "costi": {"BTC_EUR": Costi(commissione=0.0005, slittamento=0.0005, fin_long_annuo=0.10, fin_short_annuo=0.0)},
     "partenza": "2026-12-07"},
    {**_s("v_oro_rotture", "Rotture a 20 giorni con media 200 sull'oro, long e short", "fuori concorso", "1d", ["ORO_EUR"],
          lambda d: SV.rotture(d, "ORO_EUR", "donchian", "LS"), "Video del 6/12/2026 (TradeIQ), applicato all'oro",
          "Long sull'oro quando rompe il massimo di 20 giorni sopra la media a 200, short quando rompe il minimo "
          "sotto la media (CFD). Sul passato 2018-2026: 0% l'anno, calo massimo 41% (oro tenuto +14%)."), "costi": COSTI_CFD_ORO, "partenza": "2026-12-07"},
    # --- 6/12/2026 sera: le 5 opzioni «più ritorni» provate tutte (scratch prova5.py e ttfm.py, risultati nella
    # pagina «Prova delle 5 strategie»). Entrano solo le 2 che battono il loro riferimento; scartate: monete +
    # Tartaruga (+19% l'anno, calo 71%, peggio del Profilo 5), oro solo long con rotture (+1% l'anno, oro tenuto
    # +14%), TTFM sull'oro a 1 ora (−12% l'anno 2021-2026, in perdita ogni anno).
    {**_s("v_turtle_leva", "Tartarughe su bitcoin con leva 1,5", "fuori concorso", "1d", ["BTC_EUR"],
          lambda d: SV.rotture(d, "BTC_EUR", "turtle", "L") * 1.5, "Opzione 1 del 6/12/2026 (Tartaruga con leva)",
          "Stesse entrate e uscite delle Tartarughe, ma con 1,5 volte i soldi (contratti a leva: commissione 0,05%, "
          "finanziamento 11,6% l'anno). Sul passato 2018-2026: +33% l'anno, calo massimo 65% (Tartarughe senza leva "
          "+27%, calo 48%)."),
     "costi": {"BTC_EUR": Costi(commissione=0.0005, slittamento=0.0005, fin_long_annuo=0.116)}, "partenza": "2026-12-07"},
    {**_s("v_nasdaq_oro", "Metà Nasdaq a leva 2 con filtro + metà oro tenuto", "fuori concorso", "1d",
          ["ORO_EUR", "LQQ_EUR", "LIQ", "QQQ_USD"], SV.nasdaq_e_oro, "Opzione 3 del 6/12/2026 (Nasdaq ×2 + oro)",
          "Metà del capitale fa come «Nasdaq 100 a leva 2 con filtro» (ETF LQQ sopra la media a 150 giorni, "
          "altrimenti liquidità all'€STR), l'altra metà è oro (PAXG) tenuto. Sul passato 2018-2026: +23% l'anno, "
          "calo massimo 27%, un solo anno in perdita (2022, −10%)."),
     "costi": {**costi(["ORO_EUR"]), "LQQ_EUR": COSTI_ETF, "LIQ": Costi(commissione=0.0, slittamento=0.0),
               "QQQ_USD": Costi(commissione=0.0, slittamento=0.0)},
     "partenza": "2026-12-07"},
    # --- 15/12/2026: tutte le candidate che aspettavano un sì (Alessandro, 14/12 notte: «falle entrare tutte in gara»).
    # Regole copiate dagli script delle prove con i parametri già scelti (torneo/strategie_video.py), fissate prima della
    # partenza del 15/12/2026. Fuori concorso: non contano per il verdetto della prova di 90 giorni partita il 4/11.
    # Elenco, regole e numeri onesti in ricerca/tutte_in_gara_2026-12-15/GARA_RESOCONTO.md.
    {**_s("v_nasdaq_vol", "Nasdaq a leva 2 dosato sulla volatilità", "fuori concorso", "1d", ["LQQ_EUR", "LIQ", "QQQ_USD"],
          SV.nasdaq_dosato_volatilita, "Notte del 10/12/2026 (storia lunga, verificata due volte); Moreira e Muir (2017)",
          "Una volta al mese, dopo la chiusura americana dell'ultimo giorno di borsa, misura quanto ha oscillato il Nasdaq "
          "(QQQ in dollari) negli ultimi 21 giorni e tiene 0,20 diviso quell'oscillazione volte il Nasdaq (al massimo 2) con "
          "l'ETF a leva 2 LQQ; il resto in liquidità all'€STR. Sul passato 1986-2026 (leva 2 ricostruita prima del 2009): "
          "+15,2% l'anno, calo massimo 51% (2000-2002). Sui soli dati veri di LQQ 2009-2026: +21,6% l'anno, calo 28%, ma "
          "batte solo l'86,5% delle copie a caso (ne servirebbe il 95%)."),
     "costi": {"LQQ_EUR": COSTI_ETF, "LIQ": SENZA_COSTI, "QQQ_USD": SENZA_COSTI}, "partenza": "2026-12-15"},
    {**_s("v_nasdaq_ribassi", "Nasdaq a leva 2 con filtro e ribassi brevi", "fuori concorso", "1d", ["LQQ_EUR", "LIQ", "QQQ_USD"],
          SV.nasdaq_filtro_piu_ribassi, "Ricerca di ogni notte (5/12/2026); Connors e Alvarez (2008), Nagel (2012)",
          "Come «nasdaq2» (LQQ quando il Nasdaq in dollari è sopra la media a 150 giorni); quando il filtro è spento compra "
          "LQQ solo dopo un ribasso di 1-3 giorni (RSI a 2 giorni sotto 20) e lo rivende alla prima chiusura sopra la media "
          "a 5 giorni. Provata su QLD 2006-2026: +28,4% l'anno, calo 50%; rifatta su LQQ 2009-2026 col banco corretto: "
          "+28,7% l'anno, calo 52%, ma batte solo il 67,5% delle copie a caso. Sul 1986-2005 la stessa idea cala del 90%."),
     "costi": {"LQQ_EUR": COSTI_ETF, "LIQ": SENZA_COSTI, "QQQ_USD": SENZA_COSTI}, "partenza": "2026-12-15"},
    {**_s("v_btc_mayer_stop", "Bitcoin senza le bolle con stop che segue", "fuori concorso", "1d", ["BTC_EUR", "LIQ"],
          SV.bitcoin_senza_bolle_con_stop, "Notte del 10/12/2026 (correzione C3 su btc_mayer); Kaminski e Lo (2014)",
          "Come «btc_mayer» (bitcoin sopra la media a 150 giorni e sotto 2,4 volte la media a 200), più uno stop che segue "
          "il prezzo: esce se bitcoin chiude 4 volte l'oscillazione media sotto la chiusura più alta dall'entrata, e rientra "
          "solo su un nuovo massimo di 20 giorni. Sul banco 2015-2026: +52,0% l'anno con calo massimo 44% (btc_mayer: calo "
          "57%); nell'esame dal 2023 +16,2% contro +23,9% di btc_mayer: rischia meno ma ha reso meno."),
     "costi": {**costi(["BTC_EUR"]), "LIQ": SENZA_COSTI}, "partenza": "2026-12-15"},
    {**_s("v_eth_chandelier", "Rotture a 20 giorni su ether con uscita Chandelier", "fuori concorso", "1d", ["ETH_EUR"],
          SV.eth_donchian_chandelier, "Tutti i video del 6/12/2026 (TradeIQ, tSTd_kvNFGw; prova G03)",
          "Compra ether quando chiude sopra il massimo degli ultimi 20 giorni ed è sopra la media a 200; esce allo stop "
          "iniziale (1,5 volte l'oscillazione media) o quando chiude sotto il «Chandelier» (massimo di 22 giorni meno 3 "
          "oscillazioni medie). Solo long, spot. Sul passato 2018-2026: +47,1% l'anno, calo 36%, ma solo 26 operazioni, quasi "
          "tutto il guadagno nel 2020-2021 ed ether scelto guardando indietro: sulle 64 monete del paniere la stessa regola "
          "fa +9,5% l'anno di mediana."),
     "partenza": "2026-12-15"},
    {**_s("v_miscela_m2", "Miscela M2 senza banda di rumore", "fuori concorso", "1d", ["BTC_EUR", "LQQ_EUR", "LIQ", "QQQ_USD"],
          SV.miscela_m2_eseguibile, "Notte del 10/12/2026 (miscela M2, versione eseguibile)",
          "Il 27,95% fa come «nasdaq2» e il 15,78% come «btc_mayer»; il 56,27% che in M2 andava alla banda di rumore sul "
          "Nasdaq (operazioni di 5 minuti su un CFD, che la gara non sa fare) resta in liquidità all'€STR. M2 intera: +26,3% "
          "l'anno dal 2015, calo 24%; senza la banda perde il pezzo che guadagnava nei crolli del Nasdaq, quindi rende e "
          "protegge meno."),
     "costi": {**costi(["BTC_EUR"]), "LQQ_EUR": COSTI_ETF, "LIQ": SENZA_COSTI, "QQQ_USD": SENZA_COSTI},
     "partenza": "2026-12-15"},
    {**_s("v_tartaruga_paniere", "Tartaruga 2 su 7 indici, oro e argento", "fuori concorso", "1d",
          ["LIQ"] + SV.PANIERE_INDICI + SV.PANIERE_METALLI, SV.tartaruga_paniere,
          "Ricerca di ogni notte (11/12/2026, tema 21); Faith (2007), regole di Dennis ed Eckhardt",
          "Tartaruga sistema 2 solo lunga con CFD su Nasdaq Composite, Nikkei, DAX, CAC 40, AEX, BEL 20, Hang Seng, oro e "
          "argento: entra sopra il massimo di 55 giorni, esce sotto il minimo di 20 o allo stop a 2N; ogni unità rischia "
          "l'1% e se ne aggiunge una ogni mezzo N di salita, fino a 4. Dal 1986: +12,7% l'anno, calo 58%, esame dal 2023 "
          "+18,0%, ma perde quasi ogni anno dal 2011 al 2023 e i costi dei CFD pesano 6,3 punti l'anno. Rifatta qui dal "
          "2018 eseguendo alla seduta dopo (il 15/12): +6,0% l'anno, calo 46%."),
     "costi": COSTI_PANIERE, "soglia": 0.02, "liq_fissa": True, "partenza": "2026-12-15"},   # soglia della prova (banco: 2 punti)
]
# Oro a 1 ora, 4 ore e 1 giorno (notte del 15/12/2026, torneo/strategie_oro_tf.py): 23 regole fuori concorso
STRATEGIE += [{**_s(c["id"], c["nome"], "fuori concorso", c["tf_gara"], c["mercati"], c["f"], c["origine"],
                    c["descrizione"]),
               "costi": {**COSTI_CFD_ORO, **({SOT.TASSO: SENZA_COSTI} if SOT.TASSO in c["mercati"] else {})},
               "partenza": SOT.PARTENZA}
              for c in SOT.COMBINAZIONI]
# Le due migliori delle prove sui timeframe del 15/12/2026 (ricerca/tutti_i_timeframe_2026-12-15,
# torneo/strategie_timeframe.py): fuori concorso dal 15/12. «storia»: lo storico fisso usa i dati della ricerca;
# «giornalieri»: la regola a 4 ore legge anche le candele giornaliere chiuse di bitcoin (media a 200 giorni).
STRATEGIE += [
    {**_s("v_turtle_sol", "Tartarughe su solana, solo long", "fuori concorso", "1d", ["SOL_EUR"],
          lambda d: SV.rotture(d, "SOL_EUR", "turtle", "L"), "Prove sui timeframe del 15/12/2026 (v_turtle su solana, 1 giorno)",
          "Compra solana quando chiude sopra il massimo degli ultimi 20 giorni; vende sotto il minimo degli ultimi 10 "
          "giorni o se perde 2 volte l'oscillazione media (ATR): le regole della Tartaruga su bitcoin. Sul passato "
          "2020-2026 (candele Binance in euro) con i costi della gara: +110% l'anno, calo massimo 60%; solana ha solo "
          "6 anni di storia. Dalle prove sui timeframe del 15/12: 7 soglie su 8, manca lo Sharpe sgonfiato."),
     "storia": STF.storia_sol, "partenza": STF.PARTENZA},
    {**_s("v_donchian_4h", "Rotture a 20 giorni con media 200 su bitcoin, candele da 4 ore", "fuori concorso", "1h",
          ["BTC_EUR"], STF.donchian_4h, "Prove sui timeframe del 15/12/2026 (v_donchian su bitcoin a 4 ore, conversione A)",
          "Come il Falco, ma guarda bitcoin ogni 4 ore: compra quando una candela da 4 ore chiude sopra il massimo degli "
          "ultimi 20 giorni ed è sopra la media a 200 giorni (sulle chiusure giornaliere); esce sotto il minimo di 20 "
          "giorni o con lo stop a circa 1,5 volte l'oscillazione media di un giorno. Sul passato 2018-2026 con i costi "
          "della gara: +47% l'anno, calo massimo 40%. Dalle prove sui timeframe del 15/12: 7 soglie su 8, manca lo "
          "Sharpe sgonfiato."),
     "giornalieri": ["BTC_EUR"], "storia": STF.storia_btc_4h, "partenza": STF.PARTENZA},
]
# Le 3 migliori regole dei video provate su più timeframe il 15/12/2026, una per famiglia
# (ricerca/video_tutti_tf_2026-12-15/parte_esistenti, torneo/strategie_video_tf.py): fuori concorso dal 15/12.
# «storia»: lo storico fisso usa i dati della ricerca; «giornalieri»: l'Alligatore a 1 ora fa partire la media a 200
# giorni dalle chiusure giornaliere di bitcoin (la cache oraria della gara è più corta di 200 giorni).
STRATEGIE += [
    {**_s("v_rsi70_eth_4h", "RSI sopra 70 come spinta su ether, candele da 4 ore", "fuori concorso", "1h", ["ETH_EUR"],
          SVT.rsi70_eth_4h, "Regole dei video su più timeframe del 15/12/2026 (G06, Unbiased Trading: RSI come spinta, "
          "ether a 4 ore, il grafico del video)",
          "Compra ether quando l'RSI a 14 candele da 4 ore sale sopra 70, cioè quando la spinta è forte; vende quando "
          "scende sotto 30. Niente stop. Sul passato 2017-2026 (candele Binance in euro) con i costi della gara: +67% l'anno, calo "
          "massimo 58%. Dalle prove dei video su più timeframe del 15/12: 7 soglie su 8, manca lo Sharpe "
          "sgonfiato."),
     "storia": SVT.storia_eth_4h, "partenza": SVT.PARTENZA_ORARIE},
    {**_s("v_alligator_1h", "Alligatore di Williams su bitcoin, candele da 1 ora", "fuori concorso", "1h", ["BTC_EUR"],
          SVT.alligatore_1h, "Regole dei video su più timeframe del 15/12/2026 (riga 83, TradeIQ: Alligatore con lo "
          "schema R1, bitcoin a 1 ora, conversione A)",
          "Guarda bitcoin ogni ora: compra quando la media corta dell'Alligatore (5 giorni) incrocia sopra quella "
          "lunga (13 giorni) e bitcoin è sopra la media a 200 giorni; vende all'incrocio opposto o se scende di circa "
          "1,5 volte l'oscillazione media di un giorno sotto il prezzo d'entrata. Sul passato 2018-2026 (candele Binance in euro) con i costi della gara: +31% l'anno, calo "
          "massimo 32%. Dalle prove dei video su più timeframe del 15/12: 7 soglie su 8, manca lo Sharpe "
          "sgonfiato."),
     "giornalieri": ["BTC_EUR"], "storia": SVT.storia_btc_1h, "partenza": SVT.PARTENZA_ORARIE},
    {**_s("v_p1er_sol", "Canale gaussiano con filtro dei mercati laterali su solana", "fuori concorso", "1d",
          ["SOL_EUR"], SVT.p1er_sol, "Regole dei video su più timeframe del 15/12/2026 (riga 64: canale gaussiano "
          "144 / 2 con efficiency ratio, solana a 1 giorno)",
          "Compra solana quando chiude sopra la banda alta del canale gaussiano con il filtro in salita, come "
          "Maestrale su bitcoin, ma solo se il mercato non è laterale (efficiency ratio a 30 giorni almeno 0,20); "
          "vende quando chiude sotto la banda alta. Sul passato 2021-2026 (candele Binance in euro) con i costi della gara: +104% l'anno, calo "
          "massimo 53%; solana ha meno di 6 anni di storia. Dalle prove dei video su più timeframe del 15/12: "
          "6 soglie su 8, mancano gli anni di dati e lo Sharpe sgonfiato."),
     "storia": SVT.storia_sol, "partenza": SVT.PARTENZA_SOL},
]
PER_ID = {s["id"]: s for s in STRATEGIE}


def _tempo(t) -> int:
    return int(pd.Timestamp(t).timestamp())


def _metriche(eq: pd.Series, anni_per_candela: float) -> dict:
    eq = eq.dropna()
    if len(eq) < 2:
        return {}
    gg = eq.groupby(eq.index.normalize()).last()
    r = gg.pct_change().dropna()
    anni = max((gg.index[-1] - gg.index[0]).days / 365.25, 1e-9)
    sd = r.std()
    return {"rendimento": float(eq.iloc[-1] / eq.iloc[0] - 1),
            "rendimento_annuo": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / anni) - 1) if anni > 0.2 else None,
            "calo_massimo": float(-(eq / eq.cummax() - 1).min()),
            "sharpe": float(r.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0}


def _operazioni(reg: list) -> dict:
    """Riassume gli ordini in 'giri' chiusi (da entrata a uscita) per mercato, long e short: quanti, quanti
    vinti. Uno short guadagna se il prezzo d'uscita è più basso di quello d'entrata."""
    giri, aperti = [], {}
    for o in reg:
        m, prima, dopo = o["mercato"], o["peso_prima"], o["peso_dopo"]
        gira = abs(prima) > 1e-9 and abs(dopo) > 1e-9 and (prima > 0) != (dopo > 0)
        if m in aperti and (abs(dopo) <= 1e-9 or gira):
            e = aperti.pop(m)
            verso = 1.0 if e["peso_dopo"] > 0 else -1.0
            giri.append(verso * (o["prezzo"] / e["prezzo"] - 1))
        if abs(dopo) > 1e-9 and (abs(prima) <= 1e-9 or gira):
            aperti[m] = o
    vinti = [g for g in giri if g > 0]
    return {"giri_chiusi": len(giri), "quota_vinti": (len(vinti) / len(giri)) if giri else None}


def _giri(ordini: list) -> list:
    """15/12/2026: le operazioni chiuse una per una, da entrata a uscita, per mercato, long e short (stesse regole di
    _operazioni). I conti vengono dal motore, che li scrive sull'ordine che chiude (torneo/motore.py, simula):
    risultato prima dei costi (solo il movimento dei prezzi), costi (commissioni e slittamento), swap (finanziamento)
    e risultato dopo i costi. importo_eur = importo dell'entrata (in un giro da long a short: la parte che apre);
    ordini = quanti ordini ha avuto l'operazione (entrata, ribilanciamenti, uscita); motivo = il perché, se c'è.
    massimo_eur = l'importo più alto investito (dopo gli aumenti dei ribilanciamenti): è la base della percentuale,
    perché sull'importo d'entrata una posizione partita piccola e poi aumentata darebbe percentuali senza senso."""
    giri, aperti = [], {}
    for o in ordini:
        m, prima, dopo = o["mercato"], o["peso_prima"], o["peso_dopo"]
        gira = abs(prima) > 1e-9 and abs(dopo) > 1e-9 and (prima > 0) != (dopo > 0)
        e = aperti.get(m)
        if e is not None:
            e["ordini"] += 1
            if abs(dopo) > 1e-9 and not gira:
                e["massimo_eur"] = max(e["massimo_eur"], abs(dopo) * o.get("conto_eur", 0.0))
            if abs(dopo) <= 1e-9 or gira:
                del aperti[m]
                if "risultato_netto_eur" in o:
                    giri.append({"mercato": m, "verso": e["verso"], "t_entrata": e["tempo"], "prezzo_entrata": e["prezzo"],
                                 "t_uscita": o["tempo"], "prezzo_uscita": o["prezzo"], "importo_eur": e["importo_eur"],
                                 "massimo_eur": e["massimo_eur"],
                                 "ordini": e["ordini"], "lordo_eur": o["risultato_lordo_eur"], "costi_eur": o["costi_eur"],
                                 "swap_eur": o["swap_eur"], "netto_eur": o["risultato_netto_eur"],
                                 "motivo_entrata": e["motivo"], "motivo_uscita": o.get("motivo", "")})
        if abs(dopo) > 1e-9 and (abs(prima) <= 1e-9 or gira):
            entra = o["importo_eur"] - (abs(prima) * o.get("conto_eur", 0.0) if gira else 0.0)
            aperti[m] = {"verso": 1 if dopo > 0 else -1, "tempo": o["tempo"], "prezzo": o["prezzo"],
                         "importo_eur": entra, "massimo_eur": entra, "ordini": 1, "motivo": o.get("motivo", "")}
    return giri


def giro_breve(g: dict) -> dict:
    """Un'operazione chiusa in forma corta per le pagine (stato_*.json, giri_prova.json). Costi e swap sono importi
    pagati (positivi); il netto è arrotondato al centesimo e il lordo = netto + costi + swap, così le cifre mostrate
    tornano sempre tra loro. "max" (l'importo più alto investito, base della percentuale) c'è solo se i
    ribilanciamenti hanno aumentato la posizione di oltre l'1%: altrimenti la base è "eur"."""
    costi, swap, netto = round(g["costi_eur"], 2), round(g["swap_eur"], 2), round(g["netto_eur"], 2)
    breve = {"m": g["mercato"], "v": g["verso"], "te": int(g["t_entrata"]), "pe": float(f"{g['prezzo_entrata']:.6g}"),
             "tu": int(g["t_uscita"]), "pu": float(f"{g['prezzo_uscita']:.6g}"), "eur": round(g["importo_eur"], 2),
             "n": g["ordini"], "lordo": round(netto + costi + swap, 2), "costi": costi, "swap": swap, "netto": netto,
             "me": g.get("motivo_entrata") or "", "mu": g.get("motivo_uscita") or ""}
    massimo = g.get("massimo_eur") or 0.0
    if massimo > g["importo_eur"] * 1.01:
        breve["max"] = round(massimo, 2)
    return breve


def con_giornalieri(s: dict, dati: dict, giornalieri: dict) -> dict:
    """15/12/2026: una strategia a 1 ora può leggere anche le candele giornaliere chiuse di alcuni mercati (campo
    «giornalieri»), col nome «<mercato>@1d». Non si comprano: servono ai calcoli (v_donchian_4h: la media a 200
    giorni di bitcoin). Senza il campo i dati restano quelli di prima."""
    if not s.get("giornalieri"):
        return dati
    return {**dati, **{m + STF.GIORNALIERE: giornalieri[m] for m in s["giornalieri"]}}


def esegui(s: dict, chiusi: dict, correnti: dict, partenza: pd.Timestamp, capitale: float) -> dict:
    """Una strategia dal vivo: pesi decisi solo sulle candele chiuse; simulazione dalla candela prima
    della partenza fino alla candela in corso, segnata al prezzo di adesso."""
    tf = s["tf"]
    dati = {m: chiusi[tf][m] for m in s["mercati"]}
    dati_f = con_giornalieri(s, dati, chiusi.get("1d", {}))
    W = s["f"](dati_f).fillna(0.0)
    for m in s["mercati"]:
        if m not in W.columns:
            W[m] = 0.0
    W = W[s["mercati"]]
    base = s["mercati"][0]
    idx = dati[base].index
    con_ora = {}
    for m in s["mercati"]:
        df = dati[m].reindex(idx).ffill()
        c = correnti.get(tf, {}).get(m)
        if c is not None and (len(df) == 0 or c["tempo"] > df.index[-1]):
            df.loc[c["tempo"]] = [c["open"], c["high"], c["low"], c["close"], c["volume"]]
        con_ora[m] = df
    tutti = con_ora[base].index
    W = W.reindex(tutti).ffill().fillna(0.0)
    passo = pd.Timedelta(days=1) if tf == "1d" else pd.Timedelta(hours=1)
    partenza = max(partenza, pd.Timestamp(s["partenza"])) if s.get("partenza") else partenza
    # si parte dall'ultima candela PRIMA della partenza (per le criptovalute è il giorno prima; per un ETF, che non
    # ha candele nel fine settimana, è l'ultimo giorno di borsa): la sua decisione si esegue all'apertura successiva
    prima = W.loc[:partenza - passo]
    W_tutta = W
    W = pd.concat([prima.iloc[-1:], W.loc[partenza:]]) if len(prima) else W.loc[partenza:]
    # 15/12/2026: niente esecuzioni sulle candele copiate di un mercato di borsa (fine settimana, feste, candela del
    # giorno non ancora chiusa): vedi rinvia_alle_sedute
    W = rinvia_alle_sedute(W, dati, liq_resto=not s.get("liq_fissa", False))
    if len(W) < 2:                  # non ancora partita: si racconta solo cosa leggerebbe oggi
        try:
            racconto = {**MOT.racconto(s, dati_f, W_tutta.tail(2), []), "decisioni": 0, "con_ordine": 0, "senza_ordine": 0,
                        "giornale": [], "partenza": s.get("partenza")}
        except Exception as e:  # noqa: BLE001
            racconto = {"errore": f"{type(e).__name__}: {e}"}
        return {"valore": capitale, "rendimento": 0.0, "pesi": {m: 0.0 for m in s["mercati"]}, "ordini": [], "equity": [],
                "racconto": racconto}
    reg = []
    res = simula(con_ora, W, s.get("costi") or costi(s["mercati"]), capitale=capitale, soglia=s.get("soglia", 0.05),
                 candele_anno=365 if tf == "1d" else 365 * 24, registro=reg)
    eq = res.equity
    in_vigore = W.iloc[-2]          # deciso alla chiusura dell'ultima candela chiusa, eseguito ora
    ordini = [{**o, "tempo": _tempo(o["tempo"])} for o in reg]
    try:                            # 6/12/2026: il perché di ogni ordine e di ogni giorno senza ordini
        racconto = MOT.racconto(s, dati_f, W, ordini)
    except Exception as e:  # noqa: BLE001
        racconto = {"errore": f"{type(e).__name__}: {e}"}
    return {"valore": float(eq.iloc[-1]), "rendimento": float(eq.iloc[-1] / capitale - 1),
            "pesi": {m: float(in_vigore[m]) for m in s["mercati"]},
            "ordini": ordini, "racconto": racconto,
            "equity": [[_tempo(t), round(float(v), 4)] for t, v in eq.items()],
            "costi": float(res.costi), **_operazioni(reg),
            # 15/12/2026: le operazioni chiuse con i loro conti, e quelle ancora aperte (per la quadratura)
            "giri": _giri(ordini), "giri_aperti": res.giri_aperti}


def _migliaia(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def prossimo_passo(chiusi: dict) -> str:
    """Cosa deve succedere perché il canale gaussiano su bitcoin (profili 1, 2 e 3) cambi posizione."""
    d = {"BTC_EUR": chiusi["1d"]["BTC_EUR"]}
    x = ST.canale_gaussiano(d, "BTC_EUR", periodo=144, molt=2.0, livelli=True).iloc[-1]
    c = float(d["BTC_EUR"]["close"].iloc[-1])
    banda = float(x["banda_alta"])
    dist = (f"{(c / banda - 1) * 100:+.1f}".replace(".", ",")) + "%"
    if x["BTC_EUR"] > 0:
        return (f"Il canale su bitcoin è DENTRO: esce se una chiusura giornaliera scende sotto {_migliaia(banda)} € "
                f"(ultima chiusura {_migliaia(c)} €, {dist} dalla banda).")
    filtro = "in salita" if x["sale"] > 0 else "in discesa"
    return (f"Il canale su bitcoin è FUORI: rientra se chiude sopra {_migliaia(banda)} € con il filtro in salita "
            f"(ultima chiusura {_migliaia(c)} €, {dist} dalla banda; filtro {filtro}).")


def _giri_prova(s: dict, dati: dict, W: pd.DataFrame, reg: list) -> list:
    """15/12/2026: le operazioni chiuse della prova sul passato, con il perché di entrata e uscita (centro/motivi.py).
    Se il perché non si riesce a scrivere restano i conti."""
    ordini = [{**o, "tempo": _tempo(o["tempo"])} for o in reg]
    try:
        MOT.racconto(s, dati, W, ordini)
    except Exception:  # noqa: BLE001
        pass
    return _giri(ordini)


def storico(s: dict, dati_giornalieri: dict, dati_orari: dict, capitale: float = 100.0, con_giri: bool = False) -> dict:
    """La stessa strategia provata sul passato: dal 2018 (giornaliere) o da luglio 2021 (a 1 ora); con il campo
    «storia» (15/12/2026) sui dati e dal giorno della ricerca che l'ha provata.
    con_giri (15/12/2026, centro/prepara_storico.py): aggiunge le operazioni chiuse col loro perché; i conti non cambiano."""
    if s["id"] == "p5":          # monete: storico Binance in euro (torneo 2), con le monete crollate
        sys.path.insert(0, os.path.join(RADICE, "torneo"))
        import torneo2
        dati = {f"{m}_EUR": v for m, v in torneo2.carica().items()}
        inizio = "2018-03-01"
        W = s["f"](dati).fillna(0.0)
        W = W.loc[:, (W != 0).any()].loc[inizio:]
        reg = []
        res = simula({m: dati[m] for m in W.columns}, W, costi(W.columns), capitale=capitale, soglia=0.05, registro=reg)
        out = _storico_da(res, reg, inizio, capitale)
        if con_giri:
            out.update(giri=_giri_prova(s, dati, W, reg), giri_aperti=res.giri_aperti)
        return out
    if s.get("storia"):         # 15/12/2026: i dati e l'inizio della ricerca che ha provato la regola (solo sul PC)
        dati_f, inizio = s["storia"]()
        dati = {m: dati_f[m] for m in s["mercati"]}
    elif s["tf"] == "1d":
        dati = {m: dati_giornalieri[m] for m in s["mercati"]}
        inizio = "2018-01-01"
        dati_f = con_giornalieri(s, dati, dati_giornalieri)
    else:
        dati = {m: dati_orari[m] for m in s["mercati"]}
        inizio = "2021-07-01"
        dati_f = con_giornalieri(s, dati, dati_giornalieri)
    W = s["f"](dati_f).fillna(0.0)
    for m in s["mercati"]:
        if m not in W.columns:
            W[m] = 0.0
    W = rinvia_alle_sedute(W[s["mercati"]], dati, liq_resto=not s.get("liq_fissa", False)).loc[inizio:]  # 15/12/2026
    reg = []
    res = simula(dati, W, s.get("costi") or costi(s["mercati"]), capitale=capitale, soglia=s.get("soglia", 0.05),
                 candele_anno=365 if s["tf"] == "1d" else 365 * 24, registro=reg)
    out = _storico_da(res, reg, inizio, capitale)
    if con_giri:
        out.update(giri=_giri_prova(s, dati_f, W, reg), giri_aperti=res.giri_aperti)
    return out


def _storico_da(res, reg, inizio, capitale: float = 100.0) -> dict:
    eq = res.equity
    gg = eq.groupby(eq.index.normalize()).last()
    sett = gg.resample("W-SUN").last().dropna()
    anni = {}
    for a, g in gg.groupby(gg.index.year):
        prec = gg[gg.index.year < a]
        partenza = prec.iloc[-1] if len(prec) else g.iloc[0]
        anni[int(a)] = float(g.iloc[-1] / partenza - 1)
    # valore a fine giornata per ogni giorno di calendario (i giorni senza candela tengono quello del giorno prima):
    # serve alla pagina per i filtri di periodo, i mesi e il confronto tra strategie. «base» = capitale di partenza.
    cal = gg.reindex(pd.date_range(gg.index[0], gg.index[-1], freq="D")).ffill()
    return {"inizio": inizio, "metriche": {**_metriche(gg, 1), "costi_eur": float(res.costi), "ordini": res.n_ordini,
                                           **_operazioni(reg)},
            "anni": anni, "equity": [[_tempo(t), round(float(v), 2)] for t, v in sett.items()],
            "ordini": [{**o, "tempo": _tempo(o["tempo"])} for o in reg],
            "giorni": {"dal": cal.index[0].strftime("%Y-%m-%d"), "base": float(capitale),
                       "v": [float(f"{float(v):.6g}") for v in cal.values]}}   # 6 cifre: precisione 0,001%
