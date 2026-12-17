# Formato C · Scheda di run — versione 1

La Scheda di run è un file YAML, uno per ogni run. Dice **cosa** si simula (Mondo ipotetico e giornate), **con quale flotta e operatore**, **quali candidati** si confrontano, **entro quali vincoli** e **con quale obiettivo**. La compila l'[Orchestratore](../orchestratore.md) (bozza) o una persona, la approviamo noi, e da quel momento nessuno la modifica.

`domanda` non è un'impostazione: è la domanda a parole da cui la Scheda è nata, e viaggia con lei
fino all'Archivio perché il Valutatore non la vede e non può dire se il suo verdetto *risponde*. La
scrive l'[Orchestratore](../orchestratore.md); compilando a mano si può lasciare fuori.

Regola del formato: **ogni voce corrisponde a un'impostazione che esiste davvero** in city-mapper o in FleetTwin, oppure è segnata esplicitamente come "non ancora applicata". I valori non ancora decisi si scrivono `null`, mai inventati.

E al contrario: **una voce che non sta in questa pagina non è una voce in più, è un errore.** Dal
16/12 il controllo rifiuta qualsiasi chiave che il formato non conosca, a ogni livello — in cima,
dentro `mondo`, dentro `mondo.giornate`, `flotta`, `operatore`, `candidati`, `vincoli`, `obiettivo`,
`obiettivo.economia`, `mese`, `esecuzione` — e dice quale non ha capito. Prima le guardava solo
quelle che conosceva: un refuso, o una manopola che un modello linguistico si immagina scrivendo la
bozza, passava in silenzio e il run girava senza quell'impostazione, con il risultato che sembrava
rispondere a una domanda a cui nessuno aveva risposto. Se serve davvero una voce nuova, si aggiunge
prima qui e in `ftrun/scheda.py`, non nella singola Scheda.

Un'eccezione, voluta: dentro `mondo.scenario` i nomi di primo livello sono quelli di city-mapper
(controllati da sempre), ma più sotto ci sono blocchi a chiavi libere per forza — `bonus` ha un
esagono per chiave, `service_area` può essere una lista di esagoni — e lì il controllo non entra.

Il controllo automatico: `python -m ftrun.scheda esempi/scheda_prova.yaml`.

## Struttura

```yaml
formato: 1                  # versione di questo formato
nome: prova_novembre        # nome del run; diventa il nome della cartella nell'Archivio
descrizione: ...            # libera, facoltativa
domanda: ...                # facoltativa (dal 15/12): la domanda da cui è nata la Scheda, a parole
modalita: realistica        # realistica | strategica

mondo: ...                  # Mondo ipotetico e giornate → Generatore di giornate
flotta: ...                 # veicoli e batterie → Simulatore
operatore: ...              # turni e furgone → Simulatore
candidati: ...              # piani e layout da confrontare → Ricerca layout / Simulatore
vincoli: ...                # limiti entro cui cercare
obiettivo: ...              # cosa si massimizza e valori in euro
esecuzione: ...             # motore, passo, seme, orizzonte
```

## `mondo` — il Mondo ipotetico

| Voce | Valori | Dove finisce | Stato |
|---|---|---|---|
| `generatore` | `file` oppure `pytorch` | `file`: il Generatore di oggi, un file `.npz` già prodotto da city-mapper. `pytorch`: il Generatore nuovo, nello stesso job, che restituisce i due blocchi del [formato B](B-giornate.md) | `file` funziona; `pytorch` da fare (M3, Mattia); il lato script del formato B è pronto (`ftrun.formato_b`) |
| `modello_citta` | percorso | Con `pytorch`: il Modello città (solo formule). Con `file`: la cartella degli scenari già generati | — |
| `scenario` | blocco | La specifica di scenario di city-mapper (`scm.behavior scenario --spec`) | funziona |
| `scenario.month` | 1–12 | `month` | funziona |
| `scenario.rain` | true/false | `rain` | funziona |
| `scenario.precip_mm` | numero | `precip_mm` (5 se `rain` e non indicato) | funziona |
| `scenario.temp_max_c` | numero | `temp_max_c` (norma stagionale del mese se assente) | funziona |
| `scenario.holiday` | true/false | `holiday` | funziona |
| `scenario.strike` | true/false oppure le ore, es. `"08:45-15:00;18:00-24:00"` | `strike`: sciopero del trasporto locale. `true` = le sue fasce abituali. Facoltativa: assente = nessuno sciopero; nei file a giorni le date vere portano già il loro | funziona con un Modello città stimato con gli scioperi (dalla v0.8); uno precedente la rifiuta |
| `scenario.rail_strike` | true/false | `rail_strike`: sciopero dei treni con il trasporto locale regolare. Facoltativa | come sopra |
| `scenario.demand_scale` | numero | `demand_scale` (eventi, marketing: moltiplica la domanda latente) | funziona |
| `scenario.service_area` | `observed`, `all` o lista di esagoni | `service_area` | funziona |
| `scenario.bonus` | `observed_last`, `none` o `{esagono: %}` | `bonus` | funziona |
| `scenario.esagoni_chiusi` | lista di esagoni H3 o indici di cella | `esagoni_chiusi`: niente domanda, niente destinazioni, nessun veicolo iniziale | funziona (dal 4/12 sera, city-mapper `c85f8f2`) |
| `scenario.observed_geography` | numero da 0 a 1 | `observed_geography`: dove cade la domanda, da latente (0) alle corse osservate (1). **È una pezza per M1, non una correzione:** mescola le corse osservate dentro la domanda latente, quindi il modello non sa più dire cosa succede dove oggi non ci sono veicoli. Chiede un Modello città esportato con `--observed-geography` | funziona (dal 4/12 sera) |
| `scenario.day_factor_sd` | numero ≥ 0 | `day_factor_sd`: fattore lognormale di media 1 per ogni data, cioè la variabilità giorno per giorno (chiude M4). Vale solo per i file a giorni (`days`, `giornate`). Misurato su Milano: 0,26 | funziona (dal 4/12 sera) |
| `scenario.day_factor_seed` | intero | `day_factor_seed`: il seme di quel fattore, per rifare lo stesso mese | funziona (dal 4/12 sera) |
| `giornate` | blocco | Quali giornate si simulano | — |
| `giornate.numero` | intero ≥ 1 | Con `file`: quante estrazioni casuali dello stesso tipo di giorno (`--scenarios`). Con `pytorch`: quante giornate distinte dal calendario | funziona |
| `giornate.giorno_settimana` | 0–6 (0 = lunedì) | `--start-weekday`: oggi decide solo feriale/festivo | funziona |
| `giornate.giorni_di_fila` | intero ≥ 1 | `--days`: giorni consecutivi per giornata (il "mese vero" ne ha bisogno) | funziona, ma ripete lo stesso tipo di giorno |
| `giornate.prima_data` | data `AAAA-MM-GG` oppure assente | **Facoltativo** (dal 4/12 sera, tappa 2 del mese). La data del primo giorno nell'asse dei giorni del file (`lam_days`, `day_dates`, prodotto da `scm.behavior days`). Con essa ogni giorno usa la domanda della sua data vera, meteo e calendario compresi, e FleetTwin spegne da solo le varianti ±30 % e l'evento serale (`--use-days`, `--first-day`). Nel mese il giorno 1 è `prima_data`, il giorno 2 quello dopo e così via; il file deve avere abbastanza date | funziona |
| `giornate.rumore_fleettwin` | true/false | `CityConfig.demand_levels` e `event_probability`. `true` = come FleetTwin oggi: ±30 % casuale sulla domanda e un evento serale in un quarto delle giornate. `false` = spento (`demand_levels=(1.0,)`, `event_probability=0`), come chiede il Passo 2 | funziona |

Nel Generatore di oggi (`file`) il nome del file è `<scenario.nome_file>.npz` dentro `modello_citta`; la specifica deve coincidere con quella usata per produrlo (`scenarios.json` nella stessa cartella lo riporta). Il controllo automatico verifica che il file esista e, se c'è `scenarios.json`, che la specifica combaci.

| `anelli_a_piedi` | `0` (predefinito) o `1` | **Facoltativo** (dal 4/12 sera). `1`: una richiesta senza veicolo nel proprio esagono può prenderne uno in uno dei sei esagoni accanto (circa 460 m). Richiede FleetTwin con `walk_rings` (problema R7, in `main` dal 4/12); con `0` o assente nulla cambia |
| `probabilita_a_piedi` | numero tra `0` e `1` | **Facoltativo**, solo con `anelli_a_piedi: 1`. Quota delle richieste senza veicolo il cui cliente cammina fino all'esagono accanto (`1` = tutti, come R7 "acceso"; `0` = nessuno, come R7 "spento"). Scelta del 4/12 sera: un cliente cammina al massimo 500 m, che a risoluzione 8 vale circa `0.08` (vedi `riferimenti/milano.yaml`, blocco `cliente`). Ogni richiesta tira a sorte una volta sola, con gli stessi numeri per tutti i piani |

## `flotta`

| Voce | Dove finisce | Note |
|---|---|---|
| `veicoli` | `FleetConfig.n_vehicles` | **Obbligatorio.** Il valore predefinito di FleetTwin è 200: va sempre scritto quello della propria flotta nel mese simulato |
| `consumo_permille_km` | `consumption_permille_per_km` | Quello del proprio veicolo, meglio se misurato sui cambi batteria. Predefinito FleetTwin 15 |
| `soglia_noleggio_permille` | `min_rentable_permille` | Es. 100 (10 %) |
| `guasti_per_corsa` | `p_fault_onsite`, `p_fault_workshop`, `p_fault_incident` | **Facoltativo** (dal 4/12). Blocco `{sul_posto, officina, incidente}`, probabilità per corsa 0–1; `null` o voce assente = valori segnaposto di FleetTwin (1 %, 0,4 %, 0,2 %). Da stimare dai danni reali (`damage_rate` del Modello città) |

## `operatore`

| Voce | Dove finisce | Note |
|---|---|---|
| `turni` | `OpsConfig.shifts`, lista di `[ora_inizio, ore]` | Es. `[[18, 4]]` = 18–22. Oggi lo stesso turno ogni giorno |
| `batterie_furgone` | `battery_capacity` | Set di batterie caricati sul furgone |
| `operatori` | — | **Non ancora applicato**: il Simulatore ha 1 operatore e 1 furgone fissi. Si scrive 1; altri valori sono modalità strategica, da fare |
| `tempi` | `OpsConfig` | **Facoltativo** (dal 4/12). Blocco con `velocita_furgone_kmh`, `cambio_batteria_s`, `riparazione_sul_posto_s`, `carico_s`, `scarico_s`, `ricarica_deposito_s`, `officina_ore`; ogni voce `null` o assente = valore segnaposto di FleetTwin (18 km/h, 240, 900, 420, 240, 900 s, 24 h). Serve a provare durate realistiche (problema R3) senza toccare il Simulatore |

## `candidati`

| Voce | Valori | Note |
|---|---|---|
| `piani` | `baseline`, `griglia36` oppure una lista di nomi della griglia | Il piano di oggi (`baseline`) è **sempre** incluso, anche se non elencato: serve al Valutatore come termine di confronto. **Stessi vincoli per tutti (dall'11/12, SIM 2):** una variante della griglia cambia solo le quattro regole che la griglia fa variare (cambio facoltativo, ore di fermo, destinazione, priorità); tutto il resto lo prende da `piano_di_oggi`: tetto agli spostamenti per turno, soglia del cambio obbligatorio, `raggio_opportunistico_m`, `raggio_coppia_m`. Prima le varianti restavano sui valori di FleetTwin, senza tetto. Con `piano_di_oggi: null` la griglia è quella di FleetTwin, invariata. Una soglia obbligatoria sopra 300 ‰ rende invalide le varianti a 300 ‰: l'Adattatore si ferma e lo dice |
| `piano_di_oggi` | `null` oppure un blocco | **Facoltativo** (dal 4/12). `null` = il baseline di FleetTwin (cambio batteria sotto 300 ‰ obbligatorio e sotto 400 ‰ se vicino, spostamento verso il centro dopo 48 h fermo, priorità rigida). Il blocco ridefinisce il piano di oggi: `cambio_batteria_obbligatorio_permille`, `cambio_batteria_opportunistico_permille`, `raggio_opportunistico_m`, `ore_fermo_per_spostamento` (ore oppure `"mai"`), `destinazione_spostamento` (`centro` / `domanda` / `zone_bonus`, cioè la zona bonus meno densa: è la regola vera, l'88 % degli spostamenti di giugno 2026 aveva una zona bonus come bersaglio; chiede un FleetTwin che la conosce, ramo `feat/spostamento-zone-bonus`), `raggio_coppia_m`, `penalita_classe_m`, `spostamenti_massimi_per_turno` (tetto agli spostamenti in un turno, dal 7/12). Il candidato si chiama comunque `baseline`. Serve a provare la regola reale degli operatori (problema R2) |
| `layout` | `osservato` oppure una lista di file `stato_flotta.npz` (formato F) | `osservato`: un solo layout per tutti i piani, quello lasciato a mezzanotte. **Lista (dal 4/12 sera, solo nel mese vero):** ogni file è un candidato in più, chiamato `layout:<nome file>`, giocato con il piano di oggi: la notte i veicoli vengono messi negli esagoni del file, batteria, guasti e occupazione restano quelli di stasera. Un lancio del Simulatore per ogni layout (più lento della griglia dei piani, che va in un lancio solo). È la giuntura con la Ricerca layout del Passo 3: quando produrrà i file, si elencano qui |

## `vincoli`

Oggi il Simulatore **non applica nessuno di questi**: la Ricerca layout del Passo 3 li userà. Si scrivono già, con `null` dove il valore non è deciso, così la Scheda non cambia forma dopo.

| Voce | Significato |
|---|---|
| `flotta_totale` | numero massimo di veicoli in servizio |
| `max_per_esagono` | veicoli massimi in un esagono a inizio giornata |
| `task_per_turno` | capacità dell'operatore (un cambio batteria semplice vale ½) |
| `area_servizio` | `observed` o `all`; deve coincidere con `mondo.scenario.service_area` |

## `obiettivo`

| Voce | Valori | Dove finisce |
|---|---|---|
| `metrica` | `service` (quota servita), `turnover` (corse per veicolo al giorno), `moved` (veicoli spostati per ora di turno), `margin` (margine mensile) | `--objective` |
| `economia.ricavo_per_corsa` | € oppure `null` | `--revenue-per-ride`; obbligatorio con `margin` |
| `economia.costo_ora_turno` | € oppure `null` | `--cost-per-shift-hour` (operatore + meccanico + furgone insieme) |
| `economia.costo_km_furgone` | € oppure `null` | `--cost-per-van-km` |
| `traguardo` | numero oppure `null` | **Non ancora applicato**: "raggiungi il 60 % al costo minimo" (proposta del 4/12) |

Con `economia` tutta `null` l'Archivio non ha le colonne in euro.

## `mese` — facoltativo: "Un mese vero, deciso notte per notte"

Se c'è, lo script è `python -m ftrun.mese` invece di `ftrun.job`. Due traiettorie giocano lo stesso mese: il **gemello** (ogni notte sceglie il candidato migliore su N versioni di domani, dallo stato di stasera) e **oggi** (il piano di oggi, sempre). Ogni giornata riparte dallo stato lasciato dalla precedente (formato F).

| Voce | Valori | Note |
|---|---|---|
| `giorni` | intero ≥ 1 | quanti giorni di fila; il giorno della settimana avanza da `giornate.giorno_settimana` |
| `versioni_di_domani` | intero ≥ 1 | quante versioni possibili di domani prova ogni notte (es. 256) |
| `seme_notte` | intero | gli id delle versioni notturne partono da qui (notte d: `seme_notte + d·versioni …`) |
| `seme_giornata_vera` | intero | id della giornata vera del giorno d = `seme_giornata_vera + d`; **mai** tra quelle notturne |
| `stato_iniziale` | percorso o `null` | un file `stato_flotta.npz` (formato F) da cui partire; `null` = lo stato iniziale di FleetTwin |
| `stato_lasciato` | `null` oppure `{peso_batteria, peso_dispersione}` | **Facoltativo** (dal 4/12 sera). Ogni notte il gemello sceglie con `punteggio = metrica attesa + peso_batteria × batteria media a fine giornata (0–1) + peso_dispersione × esagoni occupati a fine giornata / esagoni occupati all'inizio del mese`. Con `null` o pesi 0 sceglie solo in base a domani (miope: la batteria scende e la flotta si concentra). I pesi sono nella stessa scala della quota servita: 0,1 = dieci punti di quota per un punto di batteria. Valori da decidere insieme su un mese sano; `notti.csv` riporta le tre componenti e il punteggio |

Tappa 1 (4/12): ogni giornata ha lo stesso tipo di giorno del Generatore `file` (feriale/festivo dal calendario); i candidati sono piani, non layout; nessuno spostamento notturno. `giornate.giorni_di_fila` deve restare 1.

## `esecuzione`

| Voce | Valori | Dove finisce |
|---|---|---|
| `motore` | `torch` o `reference` | `--backend`. `reference` è il motore di riferimento, lento, per i test di uguaglianza |
| `dispositivo` | `cpu` o `cuda` | `--device` |
| `passo_secondi` | 300 o 900 | `--step-seconds` |
| `seme` | intero | Seme degli scenari (`scenario_seed`). Stesso seme → stessi numeri |
| `modalita_motore` | `early`, `masked`, `graph` (assente = `early`) | `simulate_batched(mode=…)`: COME il motore a lotti fa girare un passo. Le tre danno gli stessi numeri bit per bit (i test dei due motori lo verificano su ognuna): cambia solo quanto la GPU sta ferma ad aspettare l'host. `early` è il ciclo della v0.1, che a ogni giro dei lavori dell'operatore chiede all'host se ha finito; `masked` non chiede nulla; `graph` cattura il passo come grafo CUDA e lo rigioca, e vuole `dispositivo: cuda`. Da non confondere con la `modalita` in cima alla Scheda, che è realistica/strategica |
| `per_esagono` | true/false | `simulate_batched(track_spatial=…)`: salva le richieste perse per ora ed esagono e lo stato finale dei veicoli (per le mappe e per il formato F). Pesa in memoria: vedi il formato D |

## Cosa non c'è, e perché

- **Dati grezzi**: la Scheda non contiene mai corse, clienti, targhe. Solo impostazioni.
- **Modalità strategica**: in v1 `modalita: strategica` è accettata ma non fa ancora nulla di diverso; le leve (operatori, furgoni, flotta a intervalli) arrivano con il Passo 3.

## Esempio

Vedi `esempi/scheda_prova.yaml` (la Scheda di prova del test della catena) e `esempi/scheda_novembre.yaml`.

## Storia

- v1 (4/12/2026): prima versione, sulla catena di oggi. Stesso giorno: `giornate.rumore_fleettwin`, `esecuzione.per_esagono`, blocco `mese`.
- 16/12/2026: il controllo rifiuta le chiavi che non fanno parte del formato, a ogni livello
  (prima le ignorava). La forma della Scheda non cambia: cambia solo che un refuso adesso si vede.
  `domanda` resta legittima.
- 15/12/2026: voce facoltativa `domanda`, la domanda a parole da cui la Scheda è nata. Non cambia
  niente di quello che si simula: serve a fine run, per dire se il verdetto risponde a quello che era
  stato chiesto. Una Scheda senza `domanda` è valida come prima.
- 11/12/2026 (SIM 2): le varianti della griglia prendono dal piano di oggi tutto ciò che non è una regola della griglia, tetto agli spostamenti compreso. La forma della Scheda non cambia.
