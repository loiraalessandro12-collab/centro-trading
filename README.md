# Centro di controllo · trading con soldi finti

Una gara fra 23 strategie di trading con **soldi virtuali**, partita il 4 novembre 2026: la prova dura
90 giorni, fino al 1° febbraio 2027. Dal 7 novembre ci sono anche strategie solo sull'oro (long e short)
e miscele di oro e bitcoin, con regole fissate prima della partenza.
Ogni mezz'ora GitHub prende i prezzi pubblici di Kraken, rifà i conti e aggiorna la pagina:

**https://loiraalessandro12-collab.github.io/centro-trading/**

- Niente conti, niente chiavi, niente ordini veri.
- Le decisioni si prendono solo su candele già chiuse; commissioni e slittamento sono inclusi.
- Lo storico (prove dal 2018) è calcolato una volta sul PC e salvato in `centro/storico_fisso/`.
- I risultati passati non garantiscono quelli futuri. Non è un consiglio di investimento.

## Come gira

`.github/workflows/centro.yml` lancia `centro/esporta.py`, salva le candele nuove in `centro/dati/` e pubblica la
pagina con GitHub Pages. Prima, dal 15/12/2026, fa un giro della gara al minuto dell'oro
(`torneo/oro_minuti/dal_vivo/`, vedi il suo README) e ne salva i minuti, le operazioni e lo stato. Alla fine lancia `.github/workflows/pausa.yml`, che aspetta 28 minuti nell'ambiente «pausa»
(l'attesa non occupa macchine) e rilancia il giro: una catena, un giro ogni 30-31 minuti.

La catena serve perché l'orario di GitHub (`schedule`) su questo repository non è mai partito. L'orario resta, ogni
3 ore, come riserva. Se la catena si ferma, la pagina lo scrive e si riaccende da
**Actions → centro-di-controllo → Run workflow**.

Il codice arriva da una cartella sul PC con `centro/pubblica.py`: le modifiche si fanno lì, non qui.
