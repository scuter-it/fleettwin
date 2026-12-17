# L'Orchestratore — dalla domanda alla Scheda, dal verdetto al racconto

Il pezzo che chiude il giro. Oggi la Scheda di run ([formato C](formati/C-scheda.md)) si compila a
mano, voce per voce, e i risultati li legge il Valutatore in un verdetto giusto ma fitto.
L'Orchestratore sta ai due capi:

```
domanda a parole → BOZZA DI SCHEDA → job → Archivio → Valutatore → RACCONTO + proposta → domanda nuova
                   └─ Orchestratore ─┘                             └──── Orchestratore ────┘
```

In mezzo non c'è: il Simulatore e il Valutatore sono codice fisso e restano tali.

## Le due regole che lo rendono innocuo

**1. L'LLM sceglie quale manopola girare, non il numero che esce.** Non scrive YAML a mano libera:
sceglie fra le **mosse** dichiarate in `ftrun/orchestratore.py`, ognuna con la sua voce reale della
Scheda e il suo dominio. Una mossa che non esiste, o un valore fuori dominio, viene **scartata e
scritta nel rapporto**: non arriva mai nel file. Poi la bozza passa comunque da `ftrun.scheda.leggi`,
lo stesso controllo di sempre. Nessun numero di un risultato viene mai da un modello linguistico.

**2. Si parte da una Scheda già approvata.** L'Orchestratore non inventa un run da zero: prende una
Scheda che gira e muove le voci che la domanda tocca. Tutto il resto resta identico, quindi i due run
sono confrontabili — l'unica cosa che il manager di flotta vuole davvero.

E resta la regola del formato C: **la bozza la approva una persona.** Il file esce con
`# BOZZA — da approvare a mano` in testa, con la domanda, le mosse applicate e quelle scartate.

## Uso

```bash
P=python

$P -m ftrun.orchestratore mosse                      # il catalogo delle manopole

$P -m ftrun.orchestratore bozza "e se di notte spostassimo di più?" \
    --base esempi/scheda_mese_demo.yaml --out /tmp/scheda_nuova.yaml

$P -m ftrun.orchestratore lettura ~/FleetTwin_dati/archivio/mese_demo   # scrive lettura.md nel run
```

`bozza` stampa le mosse applicate (valore di prima → valore di adesso), quelle scartate con il
motivo, e si ferma con un errore se la bozza non passa il controllo del formato C.
`lettura` scrive `lettura.md` accanto a `verdetto.json`: verdetto, racconto in italiano, mosse per il
prossimo run, proposte scartate.

## Il catalogo delle mosse

Ogni mossa è una voce vera della Scheda. L'elenco aggiornato lo stampa `ftrun.orchestratore mosse`;
un test (`test/test_orchestratore.py`) controlla che ognuna atterri dove dice, e che dopo la mossa la
Scheda sia ancora valida — se qualcuno rinomina una chiave del formato C, si rompe lì e non in demo.

| Mossa | Voce della Scheda |
|---|---|
| `veicoli`, `consumo_permille_km`, `soglia_noleggio_permille` | `flotta.*` |
| `turno`, `giorni_lavorati`, `batterie_furgone` | `operatore.*` |
| `tetto_spostamenti_per_turno`, `ore_fermo_per_spostamento`, `destinazione_spostamento`, `cambio_batteria_obbligatorio_permille` | `candidati.piano_di_oggi.*` |
| `piani` | `candidati.piani` (`baseline` o `griglia36`) |
| `mese_simulato`, `domanda_moltiplicata` | `mondo.scenario.*` + `mondo.giornate.*` |
| `giorni_del_mese`, `versioni_di_domani`, `peso_batteria`, `peso_dispersione`, `seme_del_mese` | `mese.*` (`seme_del_mese` muove `seme_notte` e `seme_giornata_vera` insieme) |
| `metrica` | `obiettivo.metrica` |
| `seme` | `esecuzione.seme` |

Le due soglie di carica si somigliano e vogliono dire cose diverse, quindi la nota di ognuna lo
dice: `soglia_noleggio_permille` (il 10 %, cioè 100) è quando il veicolo **sparisce al cliente**,
`cambio_batteria_obbligatorio_permille` (il 30 %, cioè 300) è quando **entra in lista per
l'operatore**. Chi le confonde sposta la manopola sbagliata e il run risponde a un'altra domanda.

Due blocchi si possono creare se nella Scheda sono `null` o assenti, perché il formato C li dichiara
«null oppure un blocco»: `candidati.piano_di_oggi` e `mese.stato_lasciato`. Tutti gli altri devono già
esserci: una mossa sul mese, su una Scheda che non è un mese vero, si scarta invece di inventare il
blocco.

## I due giudizi, e di chi sono

Alla fine di un run ci sono due domande diverse, e vengono da due posti diversi:

| Domanda | Chi risponde | Come |
|---|---|---|
| Il run è credibile? Il gemello batte il piano di oggi? Entro quali limiti? | **il Valutatore** | codice fisso: stesso Archivio, stesso verdetto, sempre |
| Quel verdetto **risponde alla domanda che era stata fatta**? | **l'Orchestratore** | un modello linguistico, che legge la domanda e il verdetto |

Il secondo giudizio il Valutatore non può darlo, e non perché sia scritto male: **non vede la
domanda**. Un mese può essere «ok» in tutti e cinque i controlli e non rispondere per niente a quello
che era stato chiesto — è successo chiedendo gli spostamenti notturni e ottenendo un run che cambiava
le versioni di domani. È l'unica cosa che qui fa un modello linguistico, ed è quella che nessun
codice può fare, perché la domanda è in italiano.

Perché possa farla, **la domanda viaggia dentro la Scheda** (voce `domanda` del formato C, dal
15/12): in testa alla bozza c'è anche come commento, ma l'Archivio riscrive la Scheda con
`yaml.safe_dump` e i commenti si perdono per strada. In `lettura.md` il giudizio sta in chiaro sotto
il verdetto — `RISPONDE`, `NON RISPONDE`, `NON LO SO` — con scritto accanto di chi è: il verdetto è
del Valutatore e non si discute, la risposta è dell'Orchestratore e vale quanto vale. Senza la voce
`domanda` (Scheda compilata a mano) il giudizio è `NON LO SO`, qualunque cosa dica il modello: un
silenzio non diventa un sì.

E c'è un effetto di lato che vale più di un insieme di prove scritte a tavolino: con la domanda
dentro la Scheda, **ogni run vero diventa un caso di misura**. Domanda, mosse scelte, verdetto
ottenuto, e — se la persona ha corretto la bozza prima di lanciarla — anche la correzione. Il
campione per misurare quanto l'Orchestratore capisce si forma da sé, usandolo.

## Riservatezza — cosa esce da questa macchina

Con un motore **remoto** (il cloud NVIDIA) escono solo: la domanda, i nomi delle manopole con i loro
valori, e il verdetto **a parole**. Mai `riferimenti/`, mai gli importi, mai una riga di corse.

- La sintesi del run è costruita **per inclusione**: si copia solo ciò che è in elenco, quindi un
  campo nuovo del verdetto non parte da solo.
- Il controllo «il conto in euro» esce **senza la sua misura e senza la sua frase**: resta l'esito,
  che è l'informazione utile, e sparisce il numero.
- Prima di spedire, una **guardia** cerca gli importi in tutto quello che sta per partire (il simbolo
  €, una cifra attaccata a un'unità, una chiave in `_eur`). Se scatta non parte niente, e si dice di
  usare un motore in casa.

È la stessa scelta di [`ftrun/offusca.py`](../ftrun/offusca.py), applicata al testo invece che ai
numeri.

## Il motore linguistico

Tutto il dialogo con l'LLM sta in `ftrun/linguaggio.py`, che parla **API compatibile OpenAI** con
`urllib` della libreria standard: nessuna dipendenza nuova, e lo stesso codice vale per il cloud
NVIDIA e per un modello in casa. Temperatura 0 e risposta in JSON: stessa domanda, stessa Scheda.

```bash
# Nemotron sul cloud NVIDIA (l'id esatto si copia dalla pagina del modello su build.nvidia.com)
export FTRUN_LLM_URL=https://integrate.api.nvidia.com/v1
export FTRUN_LLM_MODELLO=nvidia/nemotron-3-super-120b-a12b
export FTRUN_LLM_CHIAVE_FILE=~/.nvidia_api_key        # oppure FTRUN_LLM_CHIAVE=nvapi-…

# un modello in casa (vllm, llama.cpp): non è «remoto», quindi la guardia non si attiva
export FTRUN_LLM_URL=http://localhost:8000/v1
export FTRUN_LLM_MODELLO=<quello che serve il server>
```

Senza queste variabili l'Orchestratore non parte e dice come si configura: **senza motore la Scheda si
compila a mano, come si è sempre fatto.** Nessun altro pezzo del progetto dipende da lui.

## Cosa non fa

- **Non lancia i job.** Scrive una bozza; a lanciarla è `ftrun.mese`, dalla pagina o da uno script di coda.
- **Non approva.** Lo fa una persona, ed è scritto in testa al file.
- **Non discute il verdetto.** Il Valutatore è codice fisso: l'Orchestratore lo racconta, non lo
  ribalta. Se un controllo è fallito, il racconto lo dice.
- **Non inventa numeri.** Usa solo quelli che gli arrivano; se un numero non c'è, lo dice.

## Resta da fare

- **Quale LLM**, decisione aperta: Nemotron sul cloud NVIDIA (ne escono solo domanda e numeri) oppure
  un modello in casa, che vuole una GPU. L'attacco è lo stesso per entrambi: si cambiano due
  variabili d'ambiente.
- **Una prova con un modello vero**: finora gira con il motore finto dei test. *Il metro adesso c'è*
  — [l'esame](esame.md), `python -m ftrun.esame`, misura quante domande diventano le mosse giuste su
  una serie di casi. Manca il numero: servono `FTRUN_LLM_URL`, `FTRUN_LLM_MODELLO` e la chiave.
- **Mosse sui layout** (`candidati.layout`), quando la Ricerca layout produrrà i file da elencare.
- **Accesso a Leonardo per un agente**: la sessione dura 12 ore e vuole un codice monouso. Per ora
  l'Orchestratore gira sul portatile e il job lo lancia una persona.
