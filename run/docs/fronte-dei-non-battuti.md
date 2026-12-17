# Il fronte dei non battuti, e il problema dei pareggi

## Cosa c'era prima

Il Valutatore ordina i candidati su **una** metrica, prende il migliore, e chiama vincitori
anche quelli che il migliore non batte in almeno `quota_giornate_migliori` delle giornate.
Due cose non andavano.

**Un asse solo nasconde il prezzo.** Un piano che fa più corse di solito fa anche più
lavoro. Con un numero solo quello scambio non si vede: si sceglie senza sapere cosa si sta
dando via.

**I pareggi facevano vincere tutti.** Questo è il punto grosso, e si vede solo misurandolo.

## La misura che cambia il quadro

Sul run `novembre_1024` (36 candidati, 1024 giornate), metrica `service_rate`:

| | |
|---|---|
| giornate in cui due candidati danno lo **stesso identico** valore | **54,3 %** |
| il migliore batte il peggiore, contando i pareggi come sconfitte | 32,9 % |
| il migliore batte il peggiore, sulle sole giornate **discordanti** | **72,0 %** |
| coppie su 630 che superano il 50 %, contando i pareggi | **0** |
| coppie su 630 che superano il 50 %, sulle discordanti | **382** |

Con più della metà delle giornate in pareggio, «a batte b in almeno metà delle giornate»
non può quasi mai essere vero. La conseguenza: **chiunque risultava vincitore**, qualunque
cosa dicessero i dati. I verdetti che dicevano «36 candidati quasi a pari merito; nessuna
regola distintiva» non erano un risultato sui piani — erano un artefatto del modo di contare.

La separazione c'era, ed era grossa: 72 % contro 33 %.

## Come si conta adesso

Solo le **giornate discordanti**, quelle in cui i due differiscono davvero. È il test dei
segni: una giornata in pareggio non dice niente su chi dei due è meglio, e scartarla non
butta informazione. Se due candidati non hanno nemmeno una giornata discordante sono
indistinguibili su quella metrica, e nessuno dei due batte l'altro.

## Il fronte

`a` **domina** `b` se lo batte su **ogni** obiettivo. È esigente apposta: chi è meglio su un
asse e peggio su un altro non domina, perché quello è uno scambio da decidere, non un
verdetto da calcolare. Il fronte è l'insieme dei candidati che nessun altro domina.

Gli obiettivi predefiniti sono `margin_month`, `service_rate`, `low_battery_vh`, `op_km` —
si usano quelli presenti nell'Archivio. Il margine c'è solo se la Scheda accende l'economia,
e allora le colonne in euro dell'Archivio e il verdetto del Valutatore sono due conti diversi.

**Il tetto di spesa resta un vincolo, non un asse.** Non si massimizza e non si scambia con
le corse: o un candidato ci sta dentro o è fuori dal confronto.

## Tre trappole, tutte e tre incontrate costruendolo

**1. La maledizione del vincitore peggiora con gli assi.** Più obiettivi si aggiungono, più
candidati sopravvivono, perché basta essere i migliori su **uno** per non essere battuti. Su
`novembre_base`: 2 non battuti con un obiettivo, 12 con due, 24 con tre. Quando il fronte
tiene quasi tutti, «non battuto» smette di voler dire qualcosa, e `fronte()` lo dice.

**2. Il confronto può girare in tondo.** «Batte in più della metà delle giornate» **non è
transitiva**: A può battere B, B battere C e C battere A — il paradosso di Condorcet. Quando
succede non esiste nessun imbattuto e il fronte è vuoto. Non è un errore di conto, ed è più
onesto dirlo che inventare un vincitore.

**3. Maggiore stretto, non maggiore-o-uguale.** Sulle sole discordanti le due quote sommano
a 1. Con `>=` e quota 0,5 due candidati appaiati si batterebbero **a vicenda** e sparirebbero
tutti e due dal fronte. Con questo errore il fronte veniva vuoto su 4 Archivi su 8.

## La verifica

Il fronte deve **contenere** il vincitore scalare di oggi. Se non lo contiene è un errore nel
conto, non una scoperta — un candidato che vince su una metrica non può essere dominato su un
insieme di obiettivi che la comprende.

Provato su tutti gli 8 Archivi veri disponibili, con 1, 2 e 3 obiettivi: **24 verifiche su
24**. È `test_il_fronte_contiene_il_vincitore_scalare`, che salta da solo dove gli Archivi
non ci sono.

## Cosa resta da fare

Il fronte si calcola su un Archivio esistente, quindi non tocca i motori. I due pezzi
restanti della tappa 6 invece sì — operatori come vettore (`sim_reference.py:99`,
`sim_batched.py:168`) e task come entità con finestra oraria e priorità — e vanno verificati
bit per bit sull'A100 con `leonardo/giro_totale.sbatch`, non in locale.

Resta anche aperto se l'analisi dei vincitori su una metrica sola debba adottare lo stesso
conteggio senza pareggi. Cambierebbe i verdetti già scritti, quindi è una decisione da
prendere di proposito, non di passaggio.
