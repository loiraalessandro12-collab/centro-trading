# Gara al minuto dell'oro (soldi finti)

**In breve**
- Fa girare dal vivo **58 combinazioni** d'oro in **due gruppi**, con la stessa partenza e 100 € finti ciascuna:
  - **«servono i minuti» (42)**: le 40 a 1, 3, 5 e 15 minuti e le 2 a 1 ora che guardano i minuti (apertura di New
    York, apertura del COMEX). La gara oraria (`centro/arena.py`) non le sa far girare.
  - **«ore sui minuti» (16)**: le 10 a 1 ora e le 6 a 4 ore che la gara di BOT TRADING fa già girare sulle candele
    orarie di PAXG/EUR. Qui sono eseguite sui minuti come nell'esame: stop e obiettivi controllati minuto per minuto
    dentro l'ora. Servono a vedere dal vivo quanto conta l'esecuzione (esempio: tartarughe 1h V1 fa +48% l'anno
    nell'esame sui minuti e circa +28% nella gara oraria).
  - Le giornaliere no: restano alla gara di BOT TRADING.
- Ci sono tutte, anche quelle che perdono, ognuna con la variante scelta in `torneo/oro_minuti/in_gara.json`
  (esame del 15/12/2026 sui minuti dal 2020 al 13/12/2026).
- Partenza fissa: **giorno di borsa del 15/12/2026**, cioè dalle 23:00 di Roma del 14/12. Rischio 1% a operazione.
  La notte asiatica fa eccezione, come nella prova: è un'**esposizione 1×**, cioè niente stop e tutto il capitale
  finto in oro per la notte (se l'oro sale dell'1%, il conto sale dell'1%).
- Prezzi dal vivo: **Kraken PAXG/USD** a 1 minuto (pubblico, senza chiave). PAXG è un gettone che vale un'oncia d'oro:
  segue l'oro con un piccolo premio o sconto.
- Operazioni fatte come nella prova: stesse funzioni (`strategie.py`), stesso motore (`motore.esegui`,
  `motore.con_costi`). Se nello stesso minuto si toccano stop e obiettivo, vale il caso peggiore. Costi: spread
  0,30 $ per oncia a operazione, swap alle 23:00 di Roma.
- **Nessuna strategia garantisce un guadagno.** Sono soldi finti. Esame sugli anni mai visti (dal 1/1/2024 al
  14/12/2026), dopo i costi:
  - «servono i minuti»: passano 2 su 42 (tartarughe 15m V1+BP +30% l'anno, fascia asiatica 1m V1 +8%); guadagnano
    solo 5; 13 perdono più del 20% l'anno (la peggiore, donchian 1m, −45%);
  - «ore sui minuti»: passano 6 su 16; guadagnano 12; nessuna perde più del 3% l'anno.
  - Con 58 prove, circa 1 su 20 può passare l'esame per fortuna.
- **In attesa di storico**: donchian 4h V1 e incrocio EMA 4h V2 non possono ancora operare. La loro EMA 200 sul 4 ore
  vuole 200 candele da 4 ore e lo storico (dal 30/10) ne ha 194: **potranno dal 16/12/2026 alle 07:00 di Roma**.

## Come si lancia (dalla cartella TRADING LAB)

| Comando | Cosa fa |
|---|---|
| `python torneo/oro_minuti/dal_vivo/gara_minuto.py` | una richiesta a Kraken, salva i minuti nuovi, rifà i conti, scrive i file |
| `... gara_minuto.py --solo-calcolo` | rifà i conti sui dati salvati, senza scaricare |
| `... gara_minuto.py --prova` | lancia le prove (vedi sotto); `--prova-veloce` salta quelle sui minuti Dukascopy e i tempi; `--prova-quali paxg,ore,controllo` ne lancia solo alcune |
| `... gara_minuto.py --aggiorna-varianti` | dopo che `prova.py` ha riscritto `in_gara.json`: prende varianti e combinazioni nuove |
| `... gara_minuto.py --inizializza` | storico iniziale. **Già fatto il 15/12**: non va rifatto (servirebbe `--forza` e la gara ripartirebbe) |

Esce con 0 se va tutto bene, con 2 se il controllo delle operazioni chiuse trova una differenza (dettagli in
`stato.json`). Se Kraken non risponde, il giro rifà i conti sui dati salvati e lo scrive negli avvisi.

**Quanto ci mette**: un giro intero (richiesta, conti, file) dura circa 2 secondi con lo storico di adesso
(43.000 minuti, 58 combinazioni). Misure e stime più avanti, in «Tempi».

**Dipendenze**: Python 3.12 con numpy e pandas (le stesse versioni del repo: pandas 3.0.3, numpy 2.4.6). Per internet
usa solo la libreria standard. Nessun account, nessuna chiave, nessun servizio a pagamento.

## File che scrive (tutti in questa cartella)

| File | Cosa c'è |
|---|---|
| `PAXGUSD_1m.csv` | i minuti: `minuto_utc, open, high, low, close, volume, fonte` (`binance` o `kraken`) |
| `operazioni.csv` | le operazioni chiuse (colonne qui sotto) |
| `stato.json` | la situazione di adesso, letta dal cruscotto |
| `impostazioni.json` | partenza, capitale, rischio, gruppi, combinazioni. Lo scrivono `--inizializza` e `--aggiorna-varianti`; a mano non si tocca |

`operazioni.csv` ha le colonne dei CSV di `ricerca/oro_tutte_in_gara_2026-12-15/operazioni/`, più `id`, **`gruppo`**
(`servono_minuti` o `ore_sui_minuti`, seconda colonna), `strategia`, `timeframe`, `variante`: entrata e uscita in UTC
e in ora di Roma, lato, prezzi, stop, obiettivo, tipo di uscita, risultato in $ per oncia prima e dopo i costi, % del
conto, colonne stile MetaTrader e `perche` (il motivo dell'entrata e dell'uscita in una frase). In fondo:
`capitale_prima_eur`, `risultato_eur`, `capitale_dopo_eur`. Mancano solo `variante_scelta`, `base_dati` e `periodo`,
che qui non servono. Per la notte asiatica stop, obiettivo e R sono vuoti (esposizione 1×) e la leva è 1.

`stato.json` ha:
- in generale: `nota` (soldi finti), `aggiornato_utc` e `aggiornato_roma`, `ultima_candela_*`, `ultimo_prezzo`,
  `partenza`, `fonti` (con la differenza Binance − Kraken), `kraken` (esito dell'ultima richiesta), `buchi`,
  `controllo_operazioni_chiuse`, `avvisi`, **`gruppi`** (nome, descrizione e numero di combinazioni) e `riepilogo`,
  che ha anche **`per_gruppo`** (combinazioni, posizioni aperte, operazioni chiuse, capitale di partenza e di adesso,
  quante in guadagno e in perdita, quali in attesa) e **`in_attesa_di_storico`**;
- per ogni combinazione (`combinazioni`): `id`, **`gruppo`** e **`gruppo_nome`**, `nome`, `timeframe`, `variante`,
  `esposizione_1x`, `capitale_eur` (parte da 100), `operazioni`, `vinte`, `perse`, `posizione_adesso` (compra, vendi o
  fuori), `posizione` (lato, entrata in UTC e ora di Roma, prezzo, stop, `stop_adesso` se lo stop segue il prezzo,
  obiettivo, prezzo e guadagno del momento), `perche_adesso`, `ultima_operazione`, `prova` (risultato sugli anni mai
  visti e `passa`, con una frase in `testo`) e **`storico`**: `pronta` (vero o falso), `pronta_dal_roma`,
  `che_cosa_serve`, candele che servono e candele già chiuse nello storico.

## Come lavora
1. **Raccolta.** Una sola richiesta a Kraken per giro, dall'ultimo minuto già visto. L'ultima candela è ancora in
   formazione: si scarta. Si scartano anche i minuti senza scambi: Kraken li riempie con il prezzo di prima, non sono
   prezzi veri. La prova fa lo stesso con i buchi: niente candela, mai prezzi inventati.
2. **Orari dell'XAUUSD**, come nei minuti Dukascopy della prova (controllato su più di 2 milioni di minuti dal 2020:
   il filtro non ne toglie nessuno). L'orologio è quello di New York: si apre la domenica alle 18:00 e si chiude il
   venerdì alle 17:00; pausa ogni giorno dalle 17:00 alle 18:00. In ora di Roma vuol dire chiuso dal venerdì alle 23:00
   alla domenica alle 24:00 e pausa 23:00-24:00; nelle settimane di marzo e di fine ottobre in cui USA ed Europa
   cambiano l'ora in giorni diversi, tutto un'ora prima. Feste come nella prova: chiuso il Venerdì santo, a Natale e a
   Capodanno; chiusura anticipata alla vigilia di Natale (13:45 di New York), nelle feste USA (14:30) e il giorno dopo
   il Ringraziamento (14:45).
3. **Conti.** A ogni giro si rifanno tutte le operazioni dalla partenza sullo storico salvato, per tutti e due i
   gruppi. Le candele da 1 ora e da 4 ore si fanno dai minuti come nell'esame (ore di New York; il 4 ore va dalle 17
   alle 21, dalle 21 all'1 e così via). Le entrate decise prima della partenza non contano: la gara parte senza
   posizioni. La posizione di adesso è l'ultima operazione ancora aperta a fine dati, come in
   `strategie.posizione_attuale`.
4. **Controllo.** Un'operazione già chiusa non deve cambiare mai. A ogni giro le righe di `operazioni.csv` si
   confrontano, colonna per colonna, con il calcolo nuovo. Se una cambia, resta la riga vecchia, l'errore va in
   `stato.json` (`controllo_operazioni_chiuse`) e il programma esce con 2. Un `operazioni.csv` di prima dei gruppi
   (senza la colonna `gruppo`) si legge lo stesso: la colonna si aggiunge da sola.
5. **Uscite a tempo.** Se una posizione deve chiudere a un'ora fissa (per esempio a fine giornata) e Kraken ha già
   mostrato quell'ora, anche senza scambi, la chiusura si scrive subito, al prezzo dell'ultima candela vera. È quello
   che fa la prova quando arriva la candela dopo; qui non serve aspettare la riapertura.
6. **Buchi.** Kraken tiene solo le ultime 12 ore. Se il programma non gira per più di 12 ore, quei minuti si perdono:
   il buco si segna in `stato.json` (`buchi`) e non si inventano candele.
7. **Storico che serve.** Per ogni combinazione `storico` dice se gli indicatori hanno già abbastanza candele. Il
   conto viene dal codice di `strategie.py` e `dati.py` (le medie e l'ATR vogliono la serie piena, `min_periods = n`):
   EMA 200 → 200 candele del timeframe; tartarughe → 20; candele ATR → 15; salto del lunedì → ATR 14 sulle candele
   giornaliere; struttura → due massimi e due minimi di swing confermati. Finché manca storico la strategia
   semplicemente non entra.

**Moduli della prova: nessuna modifica.** Il programma importa `dati.py`, `motore.py` e `strategie.py` di
`torneo/oro_minuti/` così come sono (per la struttura legge anche le funzioni `_swing` e `_ultimi`, senza cambiarle).
Una sola cosa in memoria, senza toccare i file: il calendario dello swap del motore arriva al 2027 e qui viene
preparato fino al 2040 (stessi numeri prima del 2028).

## Storico iniziale (fatto il 15/12/2026 dal PC)
- Binance PAXG/USDT a 1 minuto, dal 30/10/2026 al 14/12/2026 (45 giorni, 67 richieste in fila). Serve solo a far
  partire gli indicatori: la banda di rumore vuole 14 giorni, la EMA 200 a 15 minuti circa 2 giorni, a 1 ora circa
  9 giorni, a 4 ore circa 33 giorni di borsa.
- Kraken PAXG/USD dal 14/12 alle 17:14 UTC. Dove ci sono tutti e due vale Kraken.
- Differenza Binance − Kraken sui 283 minuti in comune: mediana +3,19 $ (+0,09%), massimo 8,08 $ (0,22%).
- Su GitHub Binance non serve: dagli Stati Uniti risponde 451. Dal vivo si usa solo Kraken.
- Lo storico non è stato rifatto quando sono entrate le «ore sui minuti»: per questo le due a 4 ore con la EMA 200
  aspettano fino al 16/12 (vedi «Limiti noti» per quanto ci mette la EMA ad assomigliare a quella dell'esame).

## Tempi
- **Adesso** (43.000 minuti, 58 combinazioni): conti in 0,9 secondi, giro intero 1,3 secondi, 2,3-2,7 secondi
  contando l'avvio di Python e la richiesta a Kraken. Le 16 «ore sui minuti» aggiungono pochissimo (0,1 secondi).
- **Misure sul PC** con i minuti XAUUSD Dukascopy della prova. Hanno un prezzo per ogni minuto di borsa, quindi pesano
  più di Kraken, che ha meno minuti:

  | Storico | Minuti | Conti | Giro con i file |
  |---|---|---|---|
  | 60 giorni | 57.615 | 1,9 s | 2,6 s |
  | 45 giorni + 6 mesi di gara | 219.788 | 9,5 s | 10,6 s |
  | 45 giorni + 1 anno di gara | 396.819 | 18,1 s | 20,0 s |

- La più lenta è tartarughe a 1 minuto (7,9 secondi su 18 con un anno).
- **Stima su GitHub** (2 core; il programma ne usa uno). Anche se il server fosse due volte più lento del PC: circa
  20 secondi con 6 mesi, 40 con un anno. Molto sotto i 5 minuti, quindi non serve una finestra mobile. Se tra qualche
  anno servisse, va aggiunta con una prova che le operazioni restano identiche.

## Prove (`--prova`, circa un'ora sul PC)
Rifatte il 15/12/2026 dopo l'entrata delle «ore sui minuti», su tutte le 58 combinazioni: tutte passate. Con
`--prova-uscita file.json` i numeri finiscono in un file; con `--prova-quali` se ne lanciano solo alcune
(`orari, chiamate, swap, paxg, radi, dukascopy, ore, controllo, velocita`).

1. **Dal vivo uguale alla prova.** I dati arrivano al programma a blocchi di 30 minuti, come dal vivo: a ogni blocco
   un giro vero, con il controllo delle chiuse. Alla fine il confronto, colonna per colonna, con un solo calcolo del
   motore della prova sugli stessi dati.

   | Dati | Giri | Operazioni chiuse | Identiche | Di cui «ore sui minuti» |
   |---|---|---|---|---|
   | Binance PAXG/USDT, 14 giorni (30/11 → 14/12) | 462 | 389 | 389 | 70 |
   | gli stessi con 6 minuti su 10 tolti a caso (radi come Kraken di notte) | 462 | 296 | 296 | 65 |
   | XAUUSD Dukascopy della prova, stesse date | 427 | 340 | 340 | 59 |
   | Dukascopy, solo le 16 «ore sui minuti», 120 giorni di storico prima e 28 giorni dal vivo (16/11 → 14/12) | 888 | 121 | 121 | 121 |

   Nessuna operazione diversa o mancante, nessun controllo delle chiuse fallito in 2.239 giri. 201 volte un'uscita a
   tempo è stata decisa alla frontiera («Come lavora», punto 5) e il calcolo unico le ha confermate tutte. L'ultima
   riga serve alle due a 4 ore con la EMA 200, che nelle finestre più corte non hanno ancora abbastanza storico: lì
   hanno operato (donchian 4h 2 volte, incrocio EMA 4h 1 volta). Il salto del lunedì 1h non ha operato in nessuna
   finestra: nell'esame fa 4 operazioni in 3 anni.
2. **Niente sguardo al futuro.** 40 tagli a ore scelte a caso per ogni base, anche in minuti senza scambi. Con i dati
   fino al taglio, le entrate prima del taglio e le operazioni chiuse sono identiche a quelle con tutti i dati.
   Confrontate 18.062 operazioni chiuse (4.992 delle «ore sui minuti») e 19.028 entrate sulle quattro basi: 0 errori.
3. **Orari.** Fra i 43.190 minuti salvati: 0 di sabato, 0 nella pausa 23-24 di Roma o 17-18 di New York, 0 fuori dal
   filtro. Sui 2.464.529 minuti Dukascopy della prova (dal 2020 al 13/12/2026) il filtro non ne toglie nessuno.
4. **Chiamate vere.** Kraken: una richiesta, 720 candele chiuse in 0,2 secondi. Binance: una richiesta (peso 2 su
   6.000 al minuto); lo storico iniziale ne ha fatte 67 in fila, peso massimo 114.
5. **Velocità**: vedi «Tempi».
6. **Swap fino al 2040**: stesse notti del motore su 20.000 coppie entrata-uscita prese a caso.
7. **Il controllo delle chiuse se ne accorge.** Su una cartella di prova con 389 operazioni chiuse: un file di prima
   dei gruppi (senza `gruppo`) passa; un prezzo d'uscita cambiato a mano di 1 $ viene trovato (colonna
   `prezzo_uscita`), il giro esce con errore e la riga resta com'era nel file; una riga che il calcolo non rifà viene
   segnalata come sparita e resta; le righe di una combinazione non più in gara si tolgono e si contano.

## Per la sessione «BOT TRADING»: collegarlo al lavoro di GitHub (ogni mezz'ora)

**Cosa cambia rispetto alla versione di prima (42 combinazioni)**
- **Comando, passo del lavoro, `timeout-minutes: 5` e dipendenze: tutto uguale.** Un giro dura sempre pochi secondi.
- **File da ripubblicare** (sono fra quelli che si copiano sempre): `torneo/oro_minuti/dal_vivo/gara_minuto.py`,
  `torneo/oro_minuti/dal_vivo/impostazioni.json` (adesso 58 combinazioni in due gruppi),
  `torneo/oro_minuti/in_gara.json` (esame nuovo), `torneo/oro_minuti/dal_vivo/README.md`.
- **Dati**: se `PAXGUSD_1m.csv`, `operazioni.csv` e `stato.json` sono già nel repo, **non ricopiarli**. Al primo
  giro lassù il programma aggiunge da solo la colonna `gruppo` a `operazioni.csv`, toglie le righe delle 7 varianti
  uscite e rifà dalla stessa partenza le 7 varianti nuove e le 16 «ore sui minuti». Se non sono ancora nel repo, vale
  la regola di sempre: si copiano solo la prima volta (punto 2 qui sotto).
- **Chi legge `operazioni.csv` per posizione delle colonne** deve aggiornarsi: `gruppo` è la seconda colonna. Meglio
  leggere per nome.
- **Cruscotto**: due sezioni, una per gruppo, e lo stato «in attesa» (vedi la scheda qui sotto).
- **Per il confronto con la gara oraria** usare la stessa strategia, lo stesso timeframe e la stessa variante. Nel
  nuovo `in_gara.json` 6 delle 16 hanno cambiato variante rispetto a prima: struttura 1h (V1 → V2), struttura 4h
  (V3 → V1), donchian 1h (V1 → V1+BP), candele ATR 1h (V1+BP → V2), tartarughe 1h (V1+BP → V1), incrocio EMA 1h
  (V1+BP → V1). Se la gara oraria usa ancora le varianti vecchie, il confronto su quelle 6 non è alla pari.

**Istruzioni complete**
1. **Subito prima di pubblicare**, lanciare un giro sul PC (`python torneo/oro_minuti/dal_vivo/gara_minuto.py`), così
   i dati copiati sono freschi. Il primo giro su GitHub deve partire entro 12 ore dall'ultimo giro sul PC, se no resta
   un buco (segnato in `stato.json`; la gara va avanti lo stesso).
2. **In `centro/pubblica.py`** aggiungere a `FILE` (si copiano sempre):
   `torneo/oro_minuti/dati.py`, `torneo/oro_minuti/motore.py`, `torneo/oro_minuti/strategie.py`,
   `torneo/oro_minuti/in_gara.json`, `torneo/oro_minuti/dal_vivo/gara_minuto.py`,
   `torneo/oro_minuti/dal_vivo/impostazioni.json`, `torneo/oro_minuti/dal_vivo/README.md`.
   I dati vanno copiati **solo la prima volta**, file per file: `torneo/oro_minuti/dal_vivo/PAXGUSD_1m.csv`,
   `operazioni.csv`, `stato.json`. Poi li aggiorna GitHub: ricopiarli dal PC cancellerebbe i giri fatti lassù.
   Attenzione: `SOLO_LA_PRIMA_VOLTA` lavora a cartelle e la cartella `dal_vivo` nascerebbe già con la copia di
   `gara_minuto.py`, quindi serve un controllo per file, per esempio:
   ```python
   SOLO_FILE_LA_PRIMA_VOLTA = ["torneo/oro_minuti/dal_vivo/PAXGUSD_1m.csv",
                               "torneo/oro_minuti/dal_vivo/operazioni.csv",
                               "torneo/oro_minuti/dal_vivo/stato.json"]
   # dentro copia(dest):
   for f in SOLO_FILE_LA_PRIMA_VOLTA:
       if not os.path.exists(os.path.join(dest, f)):
           os.makedirs(os.path.dirname(os.path.join(dest, f)), exist_ok=True)
           shutil.copy2(os.path.join(RADICE, f), os.path.join(dest, f))
   ```
3. **Nel lavoro di GitHub** (`centro/cloud/.github/workflows/centro.yml`), un passo **prima** di
   `python -B centro/esporta.py sito`, così la pagina legge i file nuovi:
   ```yaml
         - name: Gara al minuto dell'oro (soldi finti)
           continue-on-error: true
           timeout-minutes: 5
           run: python -B torneo/oro_minuti/dal_vivo/gara_minuto.py
   ```
   e nel passo che salva, accanto a `git add centro/dati`:
   ```
   git add torneo/oro_minuti/dal_vivo/PAXGUSD_1m.csv torneo/oro_minuti/dal_vivo/operazioni.csv torneo/oro_minuti/dal_vivo/stato.json
   ```
4. **Dipendenze**: nessuna nuova (numpy e pandas sono già in `requirements.txt`).
5. Dopo il collegamento la gara vera è quella su GitHub: i file sul PC restano indietro e non vanno ripubblicati.

## Cosa mostrare nella scheda «Oro al minuto» del cruscotto
- **In alto**: «SOLDI FINTI» (`nota`), ultimo aggiornamento e ultima candela in ora di Roma, `avvisi`, `buchi`, e un
  segnale rosso se `controllo_operazioni_chiuse.ok` è falso.
- **Due sezioni**, una per gruppo (`gruppi`, `riepilogo.per_gruppo`): in testa a ciascuna il nome, la descrizione,
  il capitale di adesso contro quello di partenza e quante combinazioni sono in guadagno e in perdita.
- **Una riga per combinazione** (`combinazioni`, filtrate per `gruppo`): nome, timeframe e variante; posizione adesso
  (compra, vendi o fuori); entrata (`posizione.entrata_roma`, `posizione.prezzo_entrata`); stop (`stop_adesso`; per
  la notte asiatica «senza stop, esposizione 1×»); obiettivo; guadagno del momento (`guadagno_usd_oz_dopo_costi`,
  `guadagno_eur_dopo_costi`); il perché (`perche_adesso`). Se `storico.pronta` è falso: «in attesa di storico, dal
  `storico.pronta_dal_roma`», in grigio.
- **Solo per «ore sui minuti»**: accanto a ogni riga il capitale della stessa strategia (stesso timeframe e stessa
  variante) nella gara oraria su PAXG/EUR, con la differenza fra le due. È il motivo per cui ci sono.
- **Ultime operazioni** (`operazioni.csv`, le più recenti per `uscita_utc`, con il gruppo): entrata e uscita in ora
  di Roma, lato, `usd_oz_prima_costi`, `usd_oz_dopo_costi`, `perche`.
- **Linea del capitale** per combinazione: `capitale_dopo_eur` lungo `uscita_utc`, partendo da 100. Accanto
  `prova.testo` e, scritto chiaro, se ha passato l'esame (`prova.passa`).
- **Grafico a candele dell'ultimo giorno** da `PAXGUSD_1m.csv` (per esempio raggruppato a 5 minuti), con le frecce
  delle entrate (verde in su per comprare, rossa in giù per vendere) e le linee di stop e obiettivo delle posizioni
  aperte.

## Quando `prova.py` rigira
- `in_gara.json` cambia: `stato.json` lo dice negli `avvisi`. I risultati dell'esame si leggono a ogni giro: basta
  copiare il nuovo `in_gara.json` nel repo.
- Per seguire varianti e combinazioni nuove: `--aggiorna-varianti` sul PC, poi ripubblicare `impostazioni.json`. Una
  combinazione nuova, o con variante nuova, parte da 100 € dalla stessa partenza (rifatta sui dati salvati); quella
  vecchia esce da `operazioni.csv`. Il 15/12 alle 7:52 sono cambiate così 7 varianti del primo gruppo (fascia
  asiatica 1m, 5m e 15m da V1+BP a V1; TTFM 5m e 15m da V2 a V1+BP; volume profile 5m da V2 a V1+BP; COMEX 1h da V1 a
  V3) e alle 8:01 sono entrate le 16 «ore sui minuti». Tutto il resto è rimasto identico, comprese le operazioni di
  struttura 15m V3; è uscita una sola operazione chiusa, quella di volume profile 5m V2.
- Se cambiano davvero le regole in `strategie.py` o `motore.py`, le operazioni chiuse possono cambiare e il controllo
  lo segnala (uscita 2). Per ripartire con le regole nuove: cancellare `operazioni.csv` nel repo; il giro dopo rifà
  tutto dalla partenza.

## Limiti noti
- **PAXG non è l'XAUUSD** del broker. A novembre 2026 PAXG/USDT di Binance stava in mediana 5,4 $ sotto l'XAUUSD
  Dukascopy della prova, con giorni da 12,5 $ sotto a 11,4 $ sopra; Kraken sta circa altri 3 $ sotto Binance. I
  movimenti minuto per minuto invece si somigliano molto (correlazione 0,91). Anche il volume è diverso (su Kraken è
  il PAXG scambiato, in MetaTrader il numero di tick): volume profile e VWAP ne risentono.
- **Pochi scambi su Kraken.** Molti minuti non hanno scambi: di giorno restano 20-30 minuti su 60, di notte anche 12.
  Le strategie che vogliono una fascia piena salteranno più giorni che nella prova:
  - **fascia asiatica** (1m, 5m, 15m e 1h) vuole almeno metà dei minuti fra le 2 e le 8 di Londra (180 su 360): il
    15/12 Kraken ne aveva 135. Con questi dati **quasi non entrerà mai**, anche se la 1m V1 passa l'esame;
  - aperture di New York e del COMEX a 1 ora (30 minuti su 60), a 15 minuti (7 su 15), finestre ICT (15 minuti
    per finestra) e banda di rumore: da controllare nei primi giorni.
- **EMA 200 a 4 ore.** Dal 16/12 c'è, ma è calcolata dal 30/10 e non dal 2020 come nell'esame. Sui minuti XAUUSD
  Dukascopy, dopo 186 candele la differenza era di 25,6 $ (0,7%); si dimezza ogni 69 candele da 4 ore (circa 2
  settimane e mezzo di borsa). Quindi per donchian 4h e incrocio EMA 4h il filtro «sopra o sotto la EMA 200» può
  dare risposte diverse dall'esame fino a gennaio-febbraio 2027. A 1 ora e sotto la differenza è già trascurabile.
- **Primi giorni.** Gli indicatori lunghi (EMA 200, banda di rumore, POC del giorno prima) mescolano Binance, circa
  3 $ più caro, e Kraken.
- **Uscite a ora fissa con pochi scambi**: si esce alla chiusura dell'ultimo minuto con scambi prima dell'ora (per la
  notte asiatica del 15/12: alle 7:58 di Roma invece delle 8:00), come fa la prova con i buchi.
- **Feste.** Il calendario è scritto nel codice con le regole viste nei dati della prova (2020-2026); se la borsa
  cambia orari, va aggiornato `feste_anno`.
