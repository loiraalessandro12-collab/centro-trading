# Il bot delle tecniche di Scalping The Bull (soldi finti)

Riconosce 28 figure spiegate nei video del canale YouTube Scalping The Bull, riscritte come regole con parole nostre, e un modello sceglie quali prendere. Sono 100 € finti: nessun ordine vero, nessuna chiave, nessun conto in borsa. **Nella prova sul passato perde, dopo i costi.** Sta in gara per vedere che cosa fa dal vivo.

## Come si lancia

| Comando | Cosa fa |
|---|---|
| `python gara_bull.py` | un giro: recupera le candele chiuse dall'ultima volta, decide, scrive i file. La prima volta fissa la partenza |
| `python gara_bull.py --cartella X` | lo stesso, ma scrive in X |
| `python prova_gara.py` | le prove: giri frequenti, passi a caso, borsa che non risponde e un giro solo devono dare le stesse operazioni (circa sei minuti) |

Serve Python 3.12 con numpy (scritto e provato con la 2.4.6). Esce con 0 se va bene, con 2 se un'operazione chiusa risulta cambiata. Se la borsa non risponde esce con 0, lo scrive in `avvisi` e recupera al giro dopo: un giro si fa tutto o per niente.

## Le tre versioni

Stesse entrate e stesse uscite, cambia solo quanto si muove.

| | `v_bull_rischio1` | `v_bull_leva10` | `v_bull_leva10_piena` |
|---|---|---|---|
| Quanto muove | rischia l'1% del conto a operazione, al massimo una volta il conto | mette a garanzia il 10% del conto, a leva 10 | mette a garanzia tutto il conto, a leva 10 |
| Chi decide | sceglie lei | copia la prima | copia la prima, una alla volta: salta quelle che arrivano mentre è dentro |
| Chiusura forzata | no | a −7% perde quella garanzia | a −7% il conto è finito |
| Da dove viene | nostra | il consiglio a chi inizia: 10 € su un conto di 100 (video `cjjh-3BsIBQ`, 6:58) | la più vicina a come opera lui: nel 2021 tutto il conto futures (video `jDRcTtgi0pQ`), oggi leva 10 al massimo (video `0EVKMQgHbLY`, 7:33) |

Di ognuna gira anche una copia a costi doppi (`capitale_costi_doppi_eur`). Se il conto non basta più per l'ordine minimo di 5 $, resta fermo con scritto «conto azzerato» e la data.

La borsa chiude da sola a −17% con leva 5, a −7% con leva 10 e a −4% con leva 20. Per la 5 e la 10 siamo un po' più severi delle fasce pubbliche di OKX; per la 20 siamo nel mezzo (da −3,7% a −4,5%).

## La prova sul passato

<!-- tabella -->
| 100 € finti diventano | gen 2023 – giu 2025, esame | lug 2025 – mar 2026, già visto | apr – dic 2026, già visto |
|---|---|---|---|
| `v_bull_rischio1` | 12,1 | 50,5 | 31,2 |
| `v_bull_rischio1`, costi doppi | 7,9 | 15,6 | 12,5 |
| `v_bull_leva10` | 4,9, fermo dal 14/07/2023, 5 liquidazioni | 5,0, fermo dal 24/08/2025, 41 liquidazioni | 5,0, fermo dal 16/04/2026, 32 liquidazioni |
| `v_bull_leva10`, costi doppi | 4,9, fermo dal 18/04/2023, 3 liquidazioni | 4,7, fermo dal 05/08/2025, 27 liquidazioni | 4,9, fermo dal 11/04/2026, 24 liquidazioni |
| `v_bull_leva10_piena` | 0,0, fermo dal 09/01/2023, 1 liquidazione | 0,0, fermo dal 02/07/2025, 1 liquidazione | 0,0, fermo dal 02/04/2026, 1 liquidazione |
| `v_bull_leva10_piena`, costi doppi | 0,0, fermo dal 09/01/2023, 1 liquidazione | 0,0, fermo dal 02/07/2025, 1 liquidazione | 0,0, fermo dal 02/04/2026, 1 liquidazione |
| `leva1_prudente` | 63,5 | 82,3 | 57,2 |
| `leva5_prudente` | 9,9, fermo dal 04/04/2024 | 9,9, fermo dal 25/02/2026, 15 liquidazioni | 10,0, fermo dal 12/08/2026, 9 liquidazioni |
| `leva20_prudente` | 2,5, fermo dal 22/04/2023, 26 liquidazioni | 2,4, fermo dal 06/08/2025, 85 liquidazioni | 2,4, fermo dal 11/04/2026, 60 liquidazioni |
| `v_bull_rischio1`, senza nessun costo | 271,6 | 360,9 | 249,9 |
<!-- fine tabella -->

**Non supera l'esame.** In trenta mesi 2.932 operazioni, −0,15% l'una dopo i costi (intervallo 5–95%: da −0,20 a −0,10). Senza costi sarebbe +0,12%: un piccolo vantaggio c'è, ma i costi (0,27%) sono più del doppio.

- **Solo la prima colonna è un esame**, guardato una volta sola il 25/12/2026. I mesi da luglio 2025 in poi li avevamo già guardati: fino a marzo 2026 per scegliere la regola, da aprile il 24/12 con le figure una per una.
- La serie di operazioni è sempre la stessa: la leva cambia solo quanto si muove. `leva1`, `leva5` e `leva20` mettono a garanzia il 10% del conto.
- **Tutto il conto a leva 10:** nell'esame finisce alla prima operazione (LDO, contro del 10,7%: controllato sulle candele a un minuto). Dipende molto dal giorno di partenza, quindi l'abbiamo fatta partire da ognuno dei 30 mesi: perde 30 volte su 30, e in 16 casi il conto finisce, di solito in tre settimane.
- La chiusura forzata si controlla sul minimo e sul massimo della candela. Se il picco sta nella stessa candela dell'ingresso non si sa quale venga prima: si conta contro.
- Le figure sul grafico giornaliero, che qui non si usano, erano state provate anche sugli anni dal 2021.
- Nella prova la lista viene da Binance, con tutti i contratti dell'epoca, anche quelli poi tolti. Dal vivo le candele sono di OKX.
- Il modello si rifà ogni mese e impara solo dai mesi precedenti.
- In `passato/` ci sono i numeri completi e il valore del conto a fine giornata, per ogni versione.

## Come decide

1. **Lista.** A ogni ora chiusa: le sette cripto salite di più in 24 ore e l'ultima, fra quelle con abbastanza scambi e quotate da almeno 120 ore. Bitcoin è sempre guardato.
2. **Figure.** Cerca le 28 figure a 5 e a 30 minuti, solo su candele chiuse.
3. **Voto.** Il modello guarda 52 cose (medie, forza rispetto a Bitcoin, ostacoli, orario, spazio…) ed entra solo se il voto è fra i migliori 2 su 100.
4. **Limiti.** Al massimo quattro operazioni insieme, una per moneta; dopo −4% nella giornata si ferma fino al giorno dopo.
5. **Uscita.** Stop, traguardo, chiusura che rinnega la figura, oppure candela che si ferma mentre è in guadagno.

Ogni giornata si decide su grafici che partono sempre dallo stesso punto, quindi il risultato non dipende da quando si lancia. Un'operazione si conta quando chiude la candela in cui è entrata.

## Costi, per lato

0,055% a mercato, 0,02% con ordine limite, scivolo 0,10% (0,05% su bitcoin ed ether), più il finanziamento vero della borsa. In media 0,25% a operazione.

## File

| File | Cosa c'è |
|---|---|
| `stato.json` | la situazione; per ogni versione c'è anche `riga_gara`, uguale alle altre strategie |
| `operazioni.csv` | le operazioni chiuse, una riga per versione, col perché in una frase |
| `lista.json` | le monete in lista adesso |
| `memoria.json` | lo stato interno: serve al giro dopo, non si tocca |
| `impostazioni.json` | partenza, regole, costi, leva |
| `prove.json` | tutte le combinazioni provate prima di arrivare a questa |

La borsa sta tutta in `borsa.py`: per cambiarla basta una classe con le stesse tre funzioni. Il modello (`motore/modello.json`) è fermo al 25/12/2026: nella prova sul passato si rifaceva ogni mese, quindi va aggiornato una volta al mese.
