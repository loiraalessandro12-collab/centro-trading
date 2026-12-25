# -*- coding: utf-8 -*-
"""Il conto di 100 euro finti: commissioni, scivolo, finanziamento, leva e liquidazione. Lo stesso codice serve alla prova sul passato e alla gara dal vivo.

Un'operazione (`op`) e' un dizionario: entra, esce (None = ancora aperta), moneta, nome, lato (1 compra, -1 vende), atr (candela media in %), prezzo0 e uscita0
(prezzi senza scivolo), limite_entra e limite_esce (ordine limite?), contro (quanto e' andata contro, in %), fin (finanziamento in % pagato da chi compra).
"""
GIORNO = 86_400_000
MERCATO, LIMITE = 0.055, 0.020                 # commissioni per lato, in % del valore mosso
SCIVOLO, SCIVOLO_GRANDI = 0.10, 0.05           # quanto si perde per lato fra prezzo voluto e ottenuto, con gli ordini a mercato
GRANDI = {"BTC", "ETH", "BTCUSDT", "ETHUSDT"}
MANTENIMENTO = 3.0                             # % che la borsa si tiene: a leva 10 chiude a -7%, a leva 5 a -17%
LIQUIDA = {20: 4.0}                            # a leva 20 la regola qui sopra sarebbe troppo severa: nelle fasce pubbliche di OKX viene fra -3,7 e -4,5%
MARGINE = 0.10                                 # quota del conto messa a garanzia a ogni operazione, nella versione prudente con la leva
RISCHIO = 0.01                                 # versione «rischio 1%»: quanto perde il conto se il prezzo va contro di una candela media e mezza
POSTI, FERMO, MINIMO = 4, 0.04, 5.0            # operazioni insieme; perdita che ferma la giornata; valore minimo di un ordine in dollari


def netto(op, volte=1.0, senza=False):
    """Risultato in % del valore mosso, tutto compreso. `volte` = 2 per i costi doppi."""
    L = op["lato"]
    sc = 0.0 if senza else (SCIVOLO_GRANDI if op["nome"] in GRANDI else SCIVOLO) * volte / 100
    entra = op["prezzo0"] * (1 + (0 if op["limite_entra"] else L * sc))
    esce = op["uscita0"] * (1 - (0 if op["limite_esce"] else L * sc))
    r = (esce / entra - 1) * L * 100
    if senza:
        return r
    paga = L * op["fin"]
    return r - ((LIMITE if op["limite_entra"] else MERCATO) + (LIMITE if op["limite_esce"] else MERCATO)) * volte - (paga * volte if paga > 0 else paga)


def soglia_liquidazione(leva):
    """Di quanto deve andare contro il prezzo, in %, perche' la borsa chiuda la posizione (margine isolato)."""
    return -LIQUIDA.get(leva, 100 / leva - MANTENIMENTO)


class Conto:
    """`decide`: sceglie con le regole del bot. Le altre versioni copiano le stesse operazioni e cambiano solo quanto muovono.
    `piena`: tutto il conto a garanzia, quindi una operazione alla volta; quelle che arrivano mentre e' dentro si saltano."""

    def __init__(self, leva=None, soldi=100.0, volte=1.0, senza=False, piena=False):
        self.leva, self.soldi, self.volte, self.senza, self.piena = leva, soldi, volte, senza, piena
        self.quota = 1.0 if piena else MARGINE
        self.aperte, self.chiuse, self.oggi, self.inizio, self.fine = [], [], -1, soldi, None

    def esito(self, p):
        """Chiude i conti di una posizione: (euro, risultato in % del valore, liquidata)."""
        r = netto(p["op"], self.volte, self.senza)
        e = p["valore"] * r / 100
        if self.leva and (p["op"]["contro"] <= soglia_liquidazione(self.leva) or e <= -p["garanzia"]):
            return -p["garanzia"], -p["garanzia"] / p["valore"] * 100, True
        return e, r, False

    def chiudi(self, fino):
        """Applica, in ordine, le uscite gia' avvenute."""
        for p in sorted((p for p in self.aperte if p["op"]["esce"] is not None and p["op"]["esce"] <= fino), key=lambda p: (p["op"]["esce"], p["op"]["entra"])):
            p["euro"], p["r"], p["liquidata"] = self.esito(p)
            p["prima"] = self.soldi
            self.soldi = max(0.0, self.soldi + p["euro"])
            p["dopo"] = self.soldi
            self.aperte.remove(p)
            self.chiuse.append(p)
            if not self.fine and not self.aperte and self.soldi * (self.quota * self.leva if self.leva else 1.0) < MINIMO:
                self.fine = p["op"]["esce"]                                # non basta piu' per nessun ordine: niente ricariche

    def valuta(self, op, decide=True):
        """Entra (restituisce la posizione) oppure dice perche' no."""
        t = op["entra"]
        self.chiudi(t)
        if t // GIORNO != self.oggi:
            self.oggi, self.inizio = t // GIORNO, self.soldi
        if self.fine:
            return "conto finito"
        if decide:
            if self.soldi < self.inizio * (1 - FERMO):
                return "fermo"
            if len(self.aperte) >= POSTI:
                return "posti"
            if any(p["op"]["moneta"] == op["moneta"] for p in self.aperte):
                return "gia' dentro"
        if self.piena and self.aperte:
            return "occupato"
        if self.leva:
            garanzia = min(self.soldi * self.quota, self.soldi - sum(p["garanzia"] for p in self.aperte))
            valore = garanzia * self.leva
        else:
            garanzia, valore = 0.0, self.soldi * min(1.0, RISCHIO / max(1.5 * op["atr"] / 100, 1e-4))
        if valore < MINIMO:
            return "ordine piccolo"                                        # moneta troppo agitata per un conto cosi' piccolo, o soldi gia' impegnati
        p = {"op": op, "valore": valore, "garanzia": garanzia}
        self.aperte.append(p)
        return p
