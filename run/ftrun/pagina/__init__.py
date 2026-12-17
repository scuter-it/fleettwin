"""La pagina unica di FleetTwin: dalla domanda al verdetto, in un posto solo.

    python -m ftrun.pagina [--archivio DIR] [--base SCHEDA ...] [--porta 8765]

Poi si apre http://127.0.0.1:8765. Cinque passi, dall'alto in basso:

1. LA DOMANDA. Si scrive a parole; l'Orchestratore la traduce in mosse del catalogo e mostra la bozza
   di Scheda (è quello che faceva la vecchia pagina `parla.py`).
2. APPROVA E LANCIA. La bozza la approva una persona, con un segno di spunta. Solo allora parte il mese
   (`ftrun.lancio`: simulazione, poi Valutatore) e la pagina mostra a che giorno è.
3. IL VERDETTO. Quello del Valutatore, con i suoi controlli, i motivi e i limiti dichiarati.
4. DOVE PERDE. Le richieste rimaste senza veicolo, esagono per esagono e ora per ora. Si legge, non pesa.
5. LE DOMANDE SUL RISULTATO. Le frasi le scrive il codice (`ftrun.fatti`), il modello sceglie quali.

DA DOVE VIENE. L'aspetto e l'idea dei passi 4 e 5 sono della demo che la mentor NVIDIA ci ha dato il
16/12 (`exception_demo`, su dati sintetici e con sei regole sue). Qui la stessa pagina legge l'Archivio
vero e mostra il verdetto del nostro Valutatore. `web/mentor.css` è il suo foglio di stile, intatto.

DOVE GIRA. Su questa macchina e solo per questa macchina: il server risponde a 127.0.0.1 e rifiuta le
richieste che arrivano da altrove. Niente chiave nella pagina: il motore linguistico si configura con
le variabili d'ambiente di sempre (`source motore.esempio.sh`). Senza motore la pagina resta in piedi:
si può lanciare la Scheda di base così com'è, e le domande sul risultato si scelgono per regola.

Solo libreria standard: niente Streamlit, niente dipendenze nuove.
"""
