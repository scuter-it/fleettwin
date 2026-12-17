# Formato D · Archivio — versione 1

L'Archivio conserva **tutti** i risultati grezzi di ogni run, non solo i migliori: ogni candidato su ogni giornata, più la Scheda usata e le versioni del codice. Non viene mai sostituito da un riassunto. Lo scrive lo script del job; lo leggono il Valutatore, l'Orchestratore e le persone (CSV: si apre con Excel, pandas, DuckDB, Streamlit).

Posto: `~/FleetTwin_dati/archivio/<nome_run>/` in casa; `$WORK/scuter/archivio/<nome_run>/` su Leonardo, poi copiato in casa. Il nome del run è quello della Scheda; un run non si sovrascrive per sbaglio.

## I file

| File | Una riga per | Contenuto |
|---|---|---|
| `scheda.yaml` | — | La Scheda usata, identica all'originale |
| `run.json` | — | Quando; versioni di fleettwin, fleettwin-run, torch, Python; file dello scenario e sua impronta (sha256); dimensioni (candidati, giornate, esagoni, veicoli, passi); motore, dispositivo, secondi; se il rumore di FleetTwin era acceso; avvisi della Scheda; cosa **non** è stato applicato |
| `risultati.csv` | candidato × giornata | I 12 contatori grezzi del Simulatore + le metriche derivate (+ euro se la Scheda ha l'economia) |
| `riassunto.csv` | candidato | Media, 10° e 90° percentile sulle giornate, per ogni metrica: è la tabella che FleetTwin stampa oggi |
| `esagoni.csv` | candidato × esagono | Veicoli a inizio giornata (il layout: oggi uguale per tutti), veicoli a fine giornata (media sulle giornate), richieste perse (media sulle giornate). Per le mappe |
| `grezzi.pt` | — | I tensori come escono dal Simulatore (vedi sotto), per il Valutatore |
| `verdetto.json` | — | Lo scrive il Valutatore, dopo (formato nel documento del Valutatore) |

## Un mese vero (`ftrun.mese`)

Stessa cartella `<archivio>/<nome_run>/`, con:

| File | Una riga per | Contenuto |
|---|---|---|
| `scheda.yaml` | — | La Scheda usata |
| `mese.json` | — | `formato_mese` (**3** dal 17/12; la 2 è del 14/12), riassunto delle due traiettorie, giorni in cui il gemello fa meglio, candidati, date, tappa, pesi dello stato lasciato, limiti dichiarati della tappa |
| `mese.csv` | giorno × traiettoria | Candidato giocato, **`data`** (la data vera, vuota in tappa 1), id della giornata vera, i 12 contatori e le metriche derivate |
| `notti.csv` | notte × candidato | Valore atteso dell'obiettivo, batteria attesa, dispersione attesa, **`spenti_attesi`**, punteggio e chi è stato scelto |
| `stati/giorno_XX_<traiettoria>.npz` | — | Formato F, lo stato a fine giornata; più `stati/giorno_00_inizio.npz` |
| `perse_ora_esagono.npz` | — | Dal formato 3: le richieste perse per ora e per esagono nelle giornate vere, per le due traiettorie. Vedi sotto |
| `verdetto.json`, `verdetto.md` | — | Li scrive `ftrun.valutatore_mese`, dopo |

Più mesi della stessa Scheda con i soli semi diversi (`leonardo/semi.sbatch`) stanno ognuno nella sua cartella `<nome>_seme<N>`; il verdetto che li mette insieme, `verdetto_semi.json` e `verdetto_semi.md`, lo scrive `ftrun.valutatore_semi` in una cartella a parte (`<nome>_semi`) e **non tocca** le cartelle dei mesi.

**Le due chiavi nuove di `mese.json`, versione 2** (si aggiungono, non cambiano niente di quello che c'era, quindi chi legge la versione 1 legge anche la 2):

| Chiave | Contenuto |
|---|---|
| `modalita` | Come il motore a lotti ha fatto girare un passo: `early`, `masked` o `graph` (vedi `esecuzione.modalita_motore` nel [formato C](C-scheda.md)). Serve a confrontare due run: gli stessi numeri in meno tempo vogliono dire che i grafi funzionano, numeri diversi vogliono dire che c'è un difetto |
| `spostamenti_notturni` | `tetto` (quanti veicoli al massimo la notte può spostare verso il layout, `null` = nessun tetto), `per_giorno`, `totale` e `token` (2 per veicolo). Senza tetto il layout si applica intero e gratis, e il risultato è un **limite superiore**, non un piano eseguibile: `limiti` lo dice a parole |

**Le due colonne nuove:** `mese.csv` ha `data` dalla tappa 2 (serve al conto in euro per sapere quanti giorni lavorati ha il mese) e `notti.csv` ha `spenti_attesi`, la quota di veicoli che domani nessuno può noleggiare — la batteria media non vede la coda, e quattro veicoli spenti in periferia per 28 giorni non si vedono in una media che sale.

**Il conto economico dichiara la sua unità.** Dal 14/12 il quinto controllo scrive `misura.unita`, e le chiavi del conto non la dicono più nel nome (`margine`, non `margine_eur`): a casa l'unità è `euro`, su Leonardo è `token`, perché l'economia in chiaro non sale su una macchina condivisa (`ftrun/offusca.py`). Chi legge il conto **prende l'unità dal campo**, non dal nome della colonna.

**Il verdetto sul mese** (`verdetto.json`, `formato_verdetto_mese` **3** dal 14/12; la 2, del 13/12, aveva le chiavi in euro) porta `verdetto` (stato e motivi), `controlli` (cinque, ognuno con esito, misura e spiegazione) e **`limiti_dichiarati`**: le attenzioni che **non** cambiano il verdetto. Chi legge il verdetto deve mostrarle, altrimenti un «ok» sembra un risultato pulito quando non lo è. Fa eccezione il controllo che si marca `blocca_verdetto` — oggi solo il conto in euro — che resta un motivo del verdetto.

**Due controlli misurati diversamente** (`formato_verdetto_mese` **5**, 14/12 sera). «La flotta non collassa» confronta la fine del mese con la fine della prima settimana della stessa traiettoria: la misura porta `prima_settimana`, `riferimento` (per traiettoria: «fine della prima settimana (giorno 7)», oppure «giorno 0» se quello stato manca), `fine_su_prima_settimana` e `livello`; il confronto dal giorno 0 resta in `fine_su_inizio` e `livello_dal_giorno_0`. «La batteria non deriva» conta i veicoli sotto la soglia di noleggio a fine mese: `veicoli_sotto_soglia_noleggio` (`inizio`, `fine` per traiettoria), `veicoli`, `soglia_noleggio_permille`, `veicoli_massimi`, `traiettorie_in_deriva`; i passi restano in `passi_batteria_bassa_al_giorno` (prima e ultima settimana) e la carica media in `batteria_media_permille`. Lo stesso mese può avere un esito diverso da quello scritto col formato 4.

**Gli indici del mese** (`formato_verdetto_mese` **4**, 14/12: la chiave `indici` si aggiunge, i cinque controlli e il verdetto sono quelli del formato 3). `indici.voci` è una lista di righe, una per indice, ognuna con `chiave`, `indice` (il nome da mostrare), `unita`, `gemello`, `oggi`, `scarto`, `cifre` e `nota`: quota servita, corse per veicolo al giorno, veicoli spostati e interventi per ora di turno, km del furgone, ore-veicolo con batteria bassa, margine del mese. Li calcola `ftrun/indici.py` sul mese intero. Tre cose da sapere leggendoli:

- **le corse per veicolo sono sulla flotta intera** (corse / veicoli / giorni). La colonna `turnover` del Simulatore divide per i veicoli in servizio e sale se si lasciano scooter scarichi: è riportata accanto con `diagnostica: true`, non è l'indice;
- **«per ora di turno» vuol dire ora lavorata**: i giorni senza turno non entrano nel denominatore, che è scritto in `indici.ore_di_turno`;
- **una voce che non si può calcolare ha i valori `null` e in `nota` «non disponibile: …» con il motivo**, mai un numero. Il margine è quello del conto del quinto controllo, nell'unità che quel conto dichiara (`unita`: `EUR` a casa, `token` su Leonardo); senza conto, non c'è margine.

**Dove il gemello perde richieste** (`formato_mese` **3** e `formato_verdetto_mese` **6**, 17/12). `ftrun.mese` salva `perse_ora_esagono.npz`: `perse` [giorni, 2, ore, esagoni] con le richieste rimaste senza veicolo nella giornata vera di ogni giorno, `traiettorie` (`gemello`, `oggi`) ed `esagoni` (indici H3, nell'ordine del mondo). Si salva sempre, anche con `esecuzione.per_esagono: false`: quella voce spegne la tabella grande delle versioni di domani, queste sono due giornate al giorno. `mese.csv`, `notti.csv` e gli stati restano quelli del formato 2, riga per riga. Il Valutatore ne ricava la chiave `dove_perde` del verdetto (`ftrun/dove_perde.py`): per ogni ambito — `tutto il mese` e, se ce ne sono, `giorni in cui il gemello fa meno corse` — il totale, le classifiche (`esagoni_peggiori`, `esagoni_migliori`, `ore_peggiori`, `esagono_ora_peggiori`) e le liste intere `per_esagono` e `per_ora`, sempre con `gemello`, `oggi` e `scarto` (gemello − oggi, positivo = il gemello ne perde di più). Ogni esagono porta la `sigla` (`H000`…, la posizione nel mondo) accanto all'indice H3. **Si legge e non pesa**: i cinque controlli e il verdetto sono quelli del formato 5, e un mese girato prima ha `disponibile: false` con il motivo.

**Il verdetto su più semi** (`verdetto_semi.json`, `formato_verdetto_semi` **2**, dal 14/12 sera; l'**1** contava i segni: `vinte`, `pari`, `perse`, `quota_vinte_o_pari`, `passa`): `ripetizioni` (`vinti_netti`, `pari`, `persi_netti`, `totale`, `esiti`, `differenza_media` in corse al giorno, `differenza_media_percento` sul piano di oggi, `fascia`, `fascia_sopra_zero`, `fascia_sotto_zero`, `giudizio`, `quota_persi_netti`, `allarme`, `regge`, più `indipendenti` e `estrazioni_in_comune`: se due mesi riusano le stesse estrazioni del caso il verdetto è «incerto»), `allarme` (`quota`, `persi_netti`, `mesi_con_controllo_fallito` — «vicino alla realtà» escluso —, `mesi_con_vicino_fallito_da_soli`, `scatta`), `vicino_alla_realta` (il controllo giudicato sulla media dei mesi: `esito`, `misura` con le corse al giorno del piano di oggi nella prima e nell'ultima settimana in media fra i mesi, le corse vere e la tolleranza, `mesi_falliti_da_soli`), `soglie` (le tre di `riferimenti/milano.yaml`, blocco `piu_semi`), `verdetto` (`stato`: ok, incerto, sfavorevole o non credibile; `motivi`; e sempre `media` in `corse_al_giorno` e `percento`), `mesi` (uno per cartella: semi, corse, differenza, `rumore_corse_al_giorno`, ripetizione vinto netto/pari/perso netto, `falliti` senza «vicino alla realtà», che sta in `vicino_alla_realta`, verdetto del mese), `indici` (la stessa tabella, media fra i mesi) e `limiti_dichiarati`. La regola è in `ftrun/ripetizioni.py`.

## Colonne di `risultati.csv`

`run`, `candidato` (il piano di oggi si chiama `baseline` ed è sempre presente), `giornata` (l'id dello scenario: con lo stesso seme, la stessa giornata), poi:

**Contatori grezzi** (interi, per giornata): `requests`, `served`, `lost`, `swaps`, `repairs`, `relocated`, `recovered`, `reloads`, `jobs`, `op_m` (metri del furgone), `low_battery_steps`, `in_service_steps`.

**Metriche derivate** (come le calcola `fleettwin.kpi`): `moved_per_shift_h`, `interventions_per_shift_h`, `service_rate` (quota servita), `op_km`, `low_battery_vh` (ore-veicolo con batteria bassa), `turnover` (corse per veicolo in servizio al giorno); con l'economia anche `revenue_month`, `logistics_month`, `margin_month`.

I nomi delle colonne restano quelli inglesi di FleetTwin, così non c'è una traduzione da tenere allineata.

## Contenuto di `grezzi.pt`

Un dizionario PyTorch:

| Chiave | Forma | Cosa |
|---|---|---|
| `candidati` | lista K | nomi dei piani, `baseline` per primo |
| `giornate` | [M] | id degli scenari |
| `kpi` | 12 tensori [K, M] | i contatori grezzi |
| `derivate` | tensori [K, M] | le metriche derivate |
| `stato` | 5 tensori [K, M, V] | stato finale di ogni veicolo: `cell`, `soc`, `idle`, `fault`, `busy` (è la base del formato F) |
| `perse_ora_esagono` | [K, M, H, C] | richieste perse per ora e per esagono (`null` se `per_esagono: false`) |
| `layout_iniziale` | [V] | esagono di ogni veicolo a inizio giornata |
| `esagoni` | lista C | indici H3 |

K = candidati, M = giornate, V = veicoli, H = ore, C = esagoni.

## Attenzioni

- **Memoria**: `perse_ora_esagono` pesa K × M × 24 × C × 8 byte: con 36 candidati, 256 giornate e 302 esagoni sono ~530 MB. Nella Scheda `esecuzione.per_esagono: false` lo spegne.
- **Il motore di riferimento** (`motore: reference`) non restituisce stato né dati per esagono: in quel caso `esagoni.csv` manca e `run.json` lo dice.
- **Niente dati personali**: nell'Archivio ci sono solo numeri simulati e indici H3.

## Storia

- v1 (4/12/2026): prima versione, sulla catena di oggi.
