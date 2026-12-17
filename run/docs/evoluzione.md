# Far evolvere il prompt con GEPA

`RUOLO_BOZZA` — il testo che spiega al modello come tradurre una domanda in mosse — è una stringa,
e una stringa si può scrivere meglio. Il problema non è riscriverla: è **sapere se la riscrittura
è migliore**.

    python -m ftrun.evoluzione --motore finto --budget 12          # prova a secco, senza rete
    python -m ftrun.evoluzione --budget 150 --uscita ~/FleetTwin_dati/evoluzione
    python -m ftrun.evoluzione --confronta ~/FleetTwin_dati/evoluzione/prompt-scelto.txt

`gepa` è la dipendenza di questo solo modulo: `pip install -r requisiti-gepa.txt`. Il resto di
`ftrun` non la importa, e su una macchina senza GEPA tutto il resto funziona lo stesso.

## Perché non basta scriverlo a mano

Il 16/12/2026 ho aggiunto due righe al prompt per chiudere un caso che sbagliava — la domanda che
nomina novembre ma chiede «lo stesso mese», dove il modello spostava anche il mese. Le due righe
dicevano, in sostanza, che una parola nominata non è un ordine.

| | prompt di allora | con le due righe |
|---|---|---|
| Treno (9 casi) | **0,944** | **0,778** |
| Messa a punto (4 casi) | **0,750** | **1,000** |

Il caso che volevo aggiustare è peggiorato (il modello ha smesso di muovere *anche* la manopola che
la domanda chiedeva), un caso che funzionava si è rotto, e uno nuovo si è risolto. Saldo negativo.

La lezione non è che il prompt non si possa migliorare: è che **una modifica va giudicata su tutti
i casi insieme**, e che l'intuizione guarda solo il caso che ha in mente. GEPA fa esattamente
quello: propone, prova su un gruppo, tiene solo quello che migliora il totale.

## Come si innesta

```
casi (esempi/domande/*.yaml) ──► ftrun.esame.valuta ──► punteggio + diagnostica
                                                               │
RUOLO_BOZZA ──► GEPA ──► riscrittura ──────────────────────────┘
                 ▲                                             │
                 └──── il modello che riflette legge la diagnostica
```

Niente di nuovo da misurare: il candidato è il prompt, il punteggio è quello dell'esame, la
diagnostica è quella che l'esame produce già. Non c'è una seconda copia del formato C, non c'è un
compilatore in più, e le Schede d'oro continuano a ricavarsi dalle mosse attese.

**Il modello che riflette è il nostro.** `ftrun/linguaggio.py` fa da modello sia per tradurre sia
per riflettere: GEPA accetta un oggetto chiamabile, quindi niente `litellm` e niente servizi a
pagamento. Per riflettere si chiede **testo libero** e non un blocco di dati: chi deve scrivere un
prompt risponde in prosa.

**I due mestieri possono volere due modelli.** Chi traduce dev'essere il modello che gira davvero,
altrimenti il punteggio non parla di niente. Chi riflette fa il lavoro difficile — legge com'è
andata e riscrive le istruzioni — e conviene che sia il più bravo che si ha: costa una chiamata
ogni minibatch, non una per caso.

    python -m ftrun.evoluzione --budget 150 \
        --modello-riflessione nvidia/nemotron-3.5-super-vl-120b-a12b

Senza quell'opzione riflette lo stesso modello che traduce: funziona, ma è come farsi correggere il
compito da chi l'ha scritto. Quale modello usiamo, e perché: [motore.md](motore.md).

**Un nome inglese, di proposito.** Il secondo parametro del valutatore si chiama `example` perché
GEPA guarda i nomi dei parametri e passa il caso solo a chi ne ha uno che si chiama così. Dentro
torna a chiamarsi caso.

## Le tre partizioni, e quella che non si tocca

GEPA vede il **treno** (da cui impara) e la **messa a punto** (con cui sceglie). Il **collaudo**
non entra nel giro: si apre una volta sola, alla fine, con `--confronta`. Un gruppo di casi
guardato durante la messa a punto ha smesso di essere un giudice.

## Il criterio di riuscita, scritto prima di lanciare

Il treno sta già a 0,944: non è nella media che si vince. La domanda è se esiste un prompt che
chiude i casi difficili **senza rompere quelli facili**. Quindi `--confronta` non guarda la media:
conta i casi **vinti** e quelli **rotti**, e dice `SI TIENE` solo se il prompt nuovo guadagna
qualcosa e non rompe niente. Esce con codice 1 quando non si tiene, così anche uno script se ne
accorge.

## Riservatezza

È la strada per cui esce di più: chi riflette legge la diagnostica intera. Due difese, una dentro
l'altra. L'esame passa già la sua diagnostica da `controlla_riservatezza`; `ftrun/evoluzione.py`
rimette la guardia **sul prompt di riflessione intero**, cioè su tutto quello che GEPA ha
impacchettato, prima che parta. Con un motore remoto, se là dentro c'è un importo non si spedisce
niente. Nelle Schede del pilota non si mette `obiettivo.metrica: margin`.

## Quanto costa

Il giro da 150 valutazioni, con un modello che ragiona, sono **due o tre ore** di chiamate: gratis
in denaro, non istantaneo. Le chiamate non si fanno in parallelo di proposito — il servizio ha un
tetto di richieste al minuto, e un giro che lo sfonda non è ripetibile.
