# L'esame dell'Orchestratore

Quante domande vere diventano le mosse giuste? Finora non lo sapevamo: l'Orchestratore l'avevamo
provato a mano, una domanda per volta. L'esame risponde con un numero, su una serie di casi scritti
da noi.

Serve a due cose, in quest'ordine. **Adesso**, a sapere dove siamo. **Dopo**, come metro: è la
misura che dice se vale la pena far evolvere il `RUOLO_BOZZA` con GEPA, e poi se l'evoluzione ha
davvero migliorato qualcosa. Senza questo numero, un'ottimizzazione non si sa nemmeno in che verso
è andata.

    python -m ftrun.esame esempi/domande/*.yaml --motore finto
    python -m ftrun.esame esempi/domande/*.yaml --partizione treno
    python -m ftrun.esame esempi/domande/*.yaml --ruolo /tmp/prompt_nuovo.txt --json /tmp/pagella.json

## Un caso costa tre righe

```yaml
caso: turno-dicembre
famiglia: turno
base: ../scheda_mese_demo.yaml
domanda: "L'operatore passa al turno 17-23, non più 18-22. Rifai il mese con l'orario nuovo."
mosse_attese: [{mossa: turno, valore: "17-23"}]
partizione: treno
```

**La Scheda d'oro non si scrive a mano.** Si ricava applicando `mosse_attese` alla base, con lo
stesso `applica` che usa l'Orchestratore. È la scelta che rende sostenibile la serie dei casi, e
vale perché l'Orchestratore parte sempre da una Scheda approvata e muove una manopola per volta:
la Scheda giusta *è* la base più le mosse giuste, per costruzione.

Se le mosse attese di un caso vengono scartate, o se la Scheda d'oro non passa le due porte, il
caso è rotto e l'esame si ferma. Un metro che si piega non misura niente, e un caso la cui risposta
giusta prenderebbe zero è peggio di un caso in meno. Il controllo gira anche come test
(`test_la_scheda_d_oro_di_ogni_caso_vero_passa_le_porte`).

**Una famiglia, una partizione.** Le parafrasi della stessa domanda stanno insieme: se una finisse
nel treno e un'altra nel collaudo, il collaudo direbbe una bugia. L'esame si ferma se succede.

## Il punteggio non è tutto o niente

Una bozza con la manopola giusta e una di troppo non vale come una risposta a caso, e un modello che
riflette ha bisogno di saperlo. Si guardano le sole manopole **rilevanti** — quelle che la Scheda
d'oro muove, più quelle che la bozza ha mosso — e il punteggio è la quota di quelle giuste.

| Cosa fa la bozza | Punteggio |
|---|---|
| La mossa giusta, e basta | 1 |
| La mossa giusta più una di troppo | 0,5 |
| Il valore sbagliato sulla manopola giusta | 0 |
| Non muove la manopola che andava mossa | 0 |
| Non muove niente, e non c'era niente da muovere | 1 |

L'uguaglianza esatta resta, ma come numero da **riportare**, non da ottimizzare: è la quota di casi
con punteggio 1 e nessuna mossa scartata. Si ottimizza sul punteggio parziale perché una Scheda con
undici voci giuste e il seme sbagliato non è una risposta a caso, e trattarla come tale butta via il
segnale che serve a migliorare.

## Due porte prima del punteggio

Una bozza che non le passa vale 0 comunque, e la diagnostica dice quale si è chiusa.

1. **È una Scheda valida**: `ftrun.scheda.leggi`, lo stesso controllo di sempre. Si importa, non si
   lancia come sottoprocesso.
2. **L'Adattatore ci costruisce i candidati senza lanciare niente**: `ftrun.adattatore.piani`. È qui
   che si vede, per esempio, che una soglia obbligatoria a 400 ‰ rende invalide le varianti a 300 ‰
   della griglia dei 36 piani.

## Riservatezza

La diagnostica che esce dall'esame è fatta per essere data in pasto a un modello che riflette,
quindi passa dalla stessa guardia della sintesi dell'Orchestratore: con un motore remoto, se dentro
c'è un importo non si spedisce niente e si dice dove si è inciampato. Un modello può infilare un
importo nel campo `perche` anche quando nessuno gliel'ha chiesto, ed è esattamente il caso che il
test copre.

Per questo nei casi dell'esame **non si mette `metrica: margin`**: tira dentro l'economia vera.

## Dove siamo

Il motore finto non muove mai niente e fa **0,062** su 16 casi: azzecca solo `due-operatori`, dove
la risposta giusta è non muovere. È il pavimento della scala, utile per sapere che un punteggio
basso non è un errore dell'esame.

Il numero con un modello vero non c'è ancora: servono `FTRUN_LLM_URL`, `FTRUN_LLM_MODELLO` e
`FTRUN_LLM_CHIAVE` (vedi `ftrun/linguaggio.py`). È il prossimo passo, ed è quello che decide se GEPA
serve.

## Come ci si innesta GEPA, quando sarà il momento

`esame.valuta(ruolo, caso, motore)` ha già la firma che vuole un valutatore di GEPA: candidato,
esempio, e in uscita punteggio più diagnostica. Il candidato da far evolvere è il `RUOLO_BOZZA`, che
è una stringa; il treno e il Pareto sono le due partizioni omonime; il collaudo si apre alla fine e
una volta sola.

Il modello che riflette si passa a GEPA come oggetto chiamabile, quindi è `ftrun/linguaggio.py` e
non serve `litellm`. Resta la regola dell'hackathon: niente servizi a pagamento.

Vedi anche `docs/orchestratore.md` e `esempi/domande/LEGGIMI.md`.
