# -*- coding: utf-8 -*-
"""Dai numeri del bot alle parole: ogni cosa che guarda, detta in italiano. Uguale all'app del telefono."""


def num(x, cifre=1):
    return f"{x:.{cifre}f}".replace(".", ",")


def pc(x, cifre=1):
    return ("+" if x > 0 else "") + num(x, cifre) + "%"


def dove(x):
    return "sopra" if x >= 0 else "sotto"


def alto(tf):
    return "4 ore" if tf == "30m" else "30 minuti"


SALE = lambda x: "sale" if x >= 0 else "scende"
FORTE = lambda x: "più forte" if x >= 0 else "più debole"
# (valore visto col suo segno vero, tf, candela media in %, ha aiutato?) -> testo; vuoto = non si racconta
FATTI = {
    **{f"d{n}": (lambda v, tf, atr, pro, n=n: f"prezzo {dove(v)} la EMA {n}") for n in (5, 10, 60, 223)},
    **{f"p{n}": (lambda v, tf, atr, pro, n=n: f"EMA {n} che {SALE(v)}") for n in (10, 60)},
    **{f"alto{n}": (lambda v, tf, atr, pro, n=n: f"a {alto(tf)} sta {dove(v)} la EMA {n}") for n in (10, 60, 223)},
    **{f"giorno{n}": (lambda v, tf, atr, pro, n=n: f"sul giornaliero sta {dove(v)} la EMA {n}") for n in (5, 10, 60)},
    "r1": lambda v, tf, atr, pro: f"{pc(v)} nell'ultima ora",
    "r4": lambda v, tf, atr, pro: f"{pc(v)} in 4 ore",
    "r24": lambda v, tf, atr, pro: f"{pc(v)} in 24 ore",
    "b1": lambda v, tf, atr, pro: f"Bitcoin {pc(v)} nell'ultima ora",
    "b4": lambda v, tf, atr, pro: f"Bitcoin {pc(v)} in 4 ore",
    "b24": lambda v, tf, atr, pro: f"Bitcoin {pc(v)} in 24 ore",
    "btc10": lambda v, tf, atr, pro: f"Bitcoin {dove(v)} la sua EMA 10 a 30 minuti",
    "btc60": lambda v, tf, atr, pro: f"Bitcoin {dove(v)} la sua EMA 60 a 30 minuti",
    "forza1": lambda v, tf, atr, pro: f"{FORTE(v)} di Bitcoin nell'ultima ora",
    "forza4": lambda v, tf, atr, pro: f"{FORTE(v)} di Bitcoin nelle ultime 4 ore",
    "tira": lambda v, tf, atr, pro: "prezzo che va di lato" if abs(v) < 0.1 else f"prezzo che {'sale' if v > 0 else 'scende'} da un po'",
    "spinta": lambda v, tf, atr, pro: f"ultime candele {'verdi' if v >= 0 else 'rosse'}",
    "atr": lambda v, tf, atr, pro: f"candele da {num(v)}% in media",
    "atr_rel": lambda v, tf, atr, pro: f"candele {'più grandi' if v >= 1 else 'più piccole'} del solito",
    "ordine": lambda v, tf, atr, pro: "movimento ordinato" if v > 0.2 else "movimento confuso",
    "incroci10": lambda v, tf, atr, pro: "grafico pulito sulla EMA 10" if v <= 8 else f"EMA 10 attraversata {round(v)} volte: grafico sporco",
    "incroci60": lambda v, tf, atr, pro: "grafico pulito sulla EMA 60" if v <= 3 else f"EMA 60 attraversata {round(v)} volte",
    "ombre": lambda v, tf, atr, pro: "candele con ombre lunghe" if v > 0.55 else "candele piene",
    "volume": lambda v, tf, atr, pro: f"scambi {dove(v)} la media",
    "posto": lambda v, tf, atr, pro: "" if v == 0 else "ultima in classifica" if v < 0 else f"{round(v)}ª in classifica",
    "var24": lambda v, tf, atr, pro: f"{pc(v)} in 24 ore" if v else "",
    "ore_in_lista": lambda v, tf, atr, pro: f"in lista da {round(v)} {'ora' if round(v) == 1 else 'ore'}" if v else "",
    "ora": lambda v, tf, atr, pro: "orario buono" if pro else "orario poco buono",
    "feriale": lambda v, tf, atr, pro: "giorno feriale" if v else "fine settimana",
    "nasdaq": lambda v, tf, atr, pro: "apertura del Nasdaq" if v else "",
    "eta": lambda v, tf, atr, pro: f"moneta giovane: {round(v)} giorni" if v < 90 else "",
    "spazio": lambda v, tf, atr, pro: ("nessuna media" if v * atr >= 20 else f"prima media a {num(v * atr)}%") + " sulla strada",
    "appoggio": lambda v, tf, atr, pro: "nessuna media alle spalle" if v * atr >= 20 else f"media alle spalle a {num(v * atr)}%",
    "dal_livello": lambda v, tf, atr, pro: f"livello a {num(abs(v) * atr)}% dal prezzo",
    "al_bersaglio": lambda v, tf, atr, pro: f"traguardo a {num(abs(v) * atr)}%",
    "allo_stop": lambda v, tf, atr, pro: "esce subito se richiude oltre il livello" if abs(v) * atr < 0.05 else f"rischio di {num(abs(v) * atr)}% fino allo stop",
    "attesa": lambda v, tf, atr, pro: "figura appena fatta" if v <= 3 else f"figura pronta da {round(v)} candele",
    "voto": lambda v, tf, atr, pro: f"{round(v)} condizioni in più dalla sua" if v else "",
    "concordi": lambda v, tf, atr, pro: f"{round(v)} figure dicono la stessa cosa" if v >= 2 else "è l'unica figura in quel verso",
    "contrari": lambda v, tf, atr, pro: f"{round(v)} figure dicono il contrario" if v else "nessuna figura contraria",
    "arrivo": lambda v, tf, atr, pro: "arriva bene al livello" if pro else "arriva male al livello",
    "tecnica": lambda v, tf, atr, pro: f"figura che in passato è andata {'meglio' if pro else 'peggio'} delle altre",
    "lato": lambda v, tf, atr, pro: "al rialzo" if v > 0 else "al ribasso",
    "tf": lambda v, tf, atr, pro: f"candele da {round(v)} minuti",
}
DI_LATO = {"d5", "d10", "d60", "d223", "p10", "p60", "alto10", "alto60", "alto223", "giorno5", "giorno10", "giorno60", "r1", "r4", "r24", "b1", "b4", "b24", "btc10", "btc60",
           "forza1", "forza4", "tira", "spinta"}


def motivi(colonne, x, pesi, lato, tf, atr, quanti=3):
    """Le cose che hanno pesato di piu', a favore e contro."""
    righe = [(c, v, p) for c, v, p in zip(colonne, x, pesi) if v == v and c in FATTI]

    def dici(l, pro):
        fuori = []
        for c, v, _ in l:
            t = FATTI[c](v * lato if c in DI_LATO else v, tf, atr, pro)
            if t and t not in fuori:
                fuori.append(t)
            if len(fuori) == quanti:
                break
        return fuori
    return dici(sorted((r for r in righe if r[2] > 0), key=lambda r: -r[2]), True), dici(sorted((r for r in righe if r[2] < 0), key=lambda r: r[2]), False)


def uscita(op):
    """Perche' il bot e' uscito."""
    su = op["lato"] > 0
    return {"stop": "ha toccato lo stop", "pareggio": "è tornato al prezzo d'ingresso, dove aveva spostato lo stop", "bersaglio": "è arrivato al traguardo",
            "rientro": f"una candela ha chiuso di nuovo {'sotto' if su else 'sopra'} il livello: la figura non vale più",
            "chiusura oltre la media": f"una candela ha chiuso {'sotto' if su else 'sopra'} la EMA {op.get('segui') or 10}: la spinta è finita",
            "incrocio delle medie": "la EMA 60 e la EMA 223 si sono incrociate", "candela stanca": "era in guadagno e la candela si è fermata: la spinta è stanca",
            "tempo": "è scaduto il tempo che si era dato"}.get(op["motivo"], op["motivo"])
