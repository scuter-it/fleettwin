# La pagina unica: dalla domanda al verdetto

Una pagina sola per fare il giro completo: scrivere la domanda, approvare la Scheda, far partire il
mese, leggere il verdetto, vedere dove il gemello perde richieste e fare domande sul risultato.

```bash
source motore.esempio.sh          # il motore linguistico (serve la chiave in ~/.chiave_nvidia)
python -m ftrun.pagina            # poi apri http://127.0.0.1:8765
```

Opzioni: `--archivio DIR` (predefinito `~/FleetTwin_dati/archivio`), `--base SCHEDA` (si può
ripetere; predefinito `esempi/scheda_mese_*.yaml`), `--modello-citta DIR`, `--porta N`.

## I cinque passi

| Passo | Cosa fa | Chi decide | Codice |
|---|---|---|---|
| 1. La domanda | traduce la domanda in mosse del catalogo e mostra la bozza di Scheda | il modello propone, il catalogo controlla | `orchestratore.bozza` |
| 2. Approva e lancia | parte solo dopo il segno di spunta di una persona; mostra a che giorno è | la persona | `ftrun/lancio.py` |
| 3. Il verdetto | stato, motivi, i cinque controlli, i limiti dichiarati | il Valutatore, codice fisso | `valutatore_mese` |
| 4. Dove perde | richieste senza veicolo per esagono e per ora; mappa e classifiche | nessuno: si legge, non pesa | `ftrun/dove_perde.py` |
| 5. Le domande | le frasi le scrive il codice, il modello sceglie quali mostrare | il modello sceglie, non scrive | `ftrun/fatti.py` |

In fondo al passo 5 c'è il giudizio dell'Orchestratore («il verdetto risponde alla domanda?» e le
mosse per il prossimo run). È l'unico punto in cui si mostrano parole del modello, e sono segnate
come tali. Il suo racconto lungo resta in `lettura.md`, nell'Archivio.

## Da dove viene

L'aspetto e l'idea dei passi 4 e 5 sono della demo che la mentor NVIDIA ci ha dato il 16/12
(`exception_demo`). Quella demo girava su dati sintetici e giudicava con sei regole sue; qui la
stessa pagina legge l'Archivio vero e mostra il verdetto del nostro Valutatore. Le sue sei regole
e i suoi dati sintetici non sono entrati. `ftrun/pagina/web/mentor.css` è il suo foglio di stile.

Ha preso il posto di `ftrun/parla.py`, la pagina Streamlit delle domande, tolta il 17/12 (il passo 1
è quello). `ftrun/visualizzatore.py` resta com'è.

## Cosa esce dalla macchina e cosa no

- La pagina risponde solo a `127.0.0.1`: da un altro computer non si apre.
- Verso il modello, se è remoto, partono la domanda e le frasi del catalogo. **Mai** gli importi in
  euro (la guardia dell'Orchestratore passa su ogni pacco) e **mai** gli indici H3: gli esagoni
  escono con una sigla (`H000`…) e una posizione nel disegno.
- La pagina non accetta percorsi di file: Schede di base, run e bozze si scelgono per nome fra
  quelli che il server conosce.

## Senza motore linguistico

La pagina resta in piedi. Si può lanciare la Scheda di base così com'è, il verdetto e «dove perde»
si leggono uguali, e alle domande sul risultato si risponde scegliendo i fatti per regola (la
pagina lo dice). Mancano solo la traduzione della domanda e il giudizio dell'Orchestratore.

## Tempi con Nemotron (provati il 17/12)

Il modello ragiona ad alta voce prima di rispondere, quindi non è istantaneo: la traduzione della
domanda in mosse prende da 40 a 90 secondi, la scelta dei fatti per una domanda sul risultato da 3 a
40, il giudizio dell'Orchestratore da uno a due minuti. Per quel giudizio la pagina dà al modello più
spazio di quello di `motore.esempio.sh` (20000 gettoni invece di 8000): con 8000 finiva lo spazio
mentre ragionava e la risposta non arrivava.

## Dove gira il mese

Il bottone lancia il mese **su questa macchina**. Per un mese su un cluster si lanciano `ftrun.mese` e `ftrun.valutatore_mese` dal proprio script di coda:
quando i risultati tornano nell'Archivio la pagina li elenca come gli altri («Refresh list»).

## Limiti

- Un mese alla volta. Un nome già in Archivio non si sovrascrive: la pagina apre quello che c'è.
- La pagina lancia solo mesi (Schede con il blocco `mese`).
- «Dove perde» c'è solo per i mesi girati da `formato_mese` 3 in poi; per i più vecchi dice
  «non disponibile».
- Chiudendo il terminale della pagina mentre un mese gira, il mese si ferma.
