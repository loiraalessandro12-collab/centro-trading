# -*- coding: utf-8 -*-
"""La borsa da cui arrivano i prezzi. Per cambiarla basta scrivere un'altra classe con le stesse tre funzioni: monete, candele, finanziamento."""
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

PASSO = {"5m": 300_000, "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
FUORI = {"USDC", "FDUSD", "TUSD", "USDE", "DAI", "USD1", "USDS", "EUR"}      # monete ferme sul dollaro o sull'euro


class ErroreBorsa(Exception):
    pass


class Okx:
    """OKX, futures senza scadenza in USDT. Tutto pubblico: nessuna chiave, nessun conto."""
    nome = "OKX"
    scambi = 2.6                    # per la stessa moneta Binance scambia circa 2,6 volte OKX (mediana misurata il 25/12/2026 su 85 monete)
    _barre = {"5m": "5m", "30m": "30m", "1h": "1H", "4h": "4H", "1d": "1Dutc"}

    def __init__(self):
        self._blocco, self._libera, self.richieste = threading.Lock(), {}, 0

    def _chiedi(self, via, coda, pausa, **q):
        url = f"https://www.okx.com/api/v5/{via}?{urllib.parse.urlencode(q)}"
        ultimo = ""
        for prova in range(6):
            with self._blocco:
                adesso = time.monotonic()
                parte = max(adesso, self._libera.get(coda, 0.0))
                self._libera[coda] = parte + pausa
                self.richieste += 1
            time.sleep(parte - adesso)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gara-bull/1"}), timeout=15) as r:
                    j = json.load(r)
                if j.get("code") == "0":
                    return j["data"]
                ultimo = f"codice {j.get('code')}: {j.get('msg')}"
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                ultimo = str(e)
            if "429" in ultimo or "50011" in ultimo:                            # troppe richieste: si fermano tutti per un po'
                with self._blocco:
                    self._libera[coda] = max(self._libera[coda], time.monotonic() + 2.5)
            else:
                time.sleep(0.5 * 2 ** prova)
        raise ErroreBorsa(f"{via} {q.get('instId', '')}: {ultimo}"[:200])

    def monete(self):
        """{nome: quando e' stata quotata}: solo cripto. Fuori i futures su azioni e materie prime."""
        d = self._chiedi("public/instruments", "altro", 0.2, instType="SWAP")
        return {x["instId"].split("-")[0]: int(x["listTime"] or 0) for x in d
                if x["settleCcy"] == "USDT" and x["state"] == "live" and x.get("instCategory") == "1" and x["ctType"] == "linear" and x["instId"].split("-")[0] not in FUORI}

    def candele(self, nome, tf, da, a):
        """Candele con apertura in [da, a), gia' chiuse: matrice con t, o, h, l, c, v (moneta), q (dollari)."""
        passo, dopo, pezzi = PASSO[tf], a, []
        while dopo > da:
            recenti = time.time() * 1000 - (dopo - 300 * passo) < 1400 * passo
            d = self._chiedi("market/candles" if recenti else "market/history-candles", "recenti" if recenti else "storia", 0.06 if recenti else 0.125,
                             instId=f"{nome}-USDT-SWAP", bar=self._barre[tf], after=dopo, limit=300)
            if not d:
                break
            pezzi += [[float(x[i]) for i in (0, 1, 2, 3, 4, 6, 7)] for x in d if x[8] == "1"]
            dopo = int(d[-1][0])
        m = np.array(pezzi, float).reshape(-1, 7)
        m = m[np.argsort(m[:, 0], kind="stable")]
        return m[(m[:, 0] >= da) & (m[:, 0] < a)]

    def finanziamento(self, nome, da, a):
        """Quote pagate da chi compra a chi vende (se positive) fra `da` e `a`, estremi esclusi: [(istante, quota)]."""
        fuori, dopo = [], a
        while dopo > da:
            d = self._chiedi("public/funding-rate-history", "quote", 0.22, instId=f"{nome}-USDT-SWAP", after=dopo, limit=100)
            fuori += [(int(x["fundingTime"]), float(x["realizedRate"] or x["fundingRate"])) for x in d]
            if len(d) < 100:
                break
            dopo = int(d[-1]["fundingTime"])
        return sorted((t, r) for t, r in fuori if da < t < a)
