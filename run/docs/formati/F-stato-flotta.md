# Formato F · Stato della flotta — versione 1

Lo stato della flotta è **la fotografia di ogni veicolo in un istante**: dove sta, quanta batteria ha, se è guasto, se è in corsa. Serve a due cose:

1. **"Un mese vero"**: lo stato a fine giornata è la partenza del giorno dopo.
2. **Layout per candidato** (Passo 3): un layout è uno stato in cui cambia solo l'esagono dei veicoli.

Il Simulatore **lo calcola già** e lo restituisce a fine simulazione (`simulate_batched(...)["state"]`); il test dei due motori controlla che sia identico tra riferimento e GPU. Salvarlo con un nome e ripartire da uno stato dato invece che da quello costruito all'inizio è fatto: `ftrun/stato.py` (`salva`, `carica`, `applica`) e `mese.stato_iniziale` nella [Scheda](C-scheda.md).

**La staffetta fra due run** — un mese che riparte dallo stato che un altro ha lasciato — è l'unico uso vero di questo formato, ed è anche l'unico modo di sbagliarlo in silenzio: se si perde un campo, il secondo mese riparte da una flotta più fresca di quella che il primo ha lasciato, e i suoi numeri sono migliori senza motivo. Dal 14/12 c'è un test che la percorre da capo a capo (`test_la_staffetta_fra_due_mesi`): consegna `stati/giorno_01_gemello.npz` del primo mese come `mese.stato_iniziale` del secondo, e controlla che esagono, batteria e passi di occupazione arrivino identici e che non sia ripartito dalla flotta fresca.

## Le cinque colonne (come sono oggi nel codice)

| Campo | Tipo | Significato | Oggi in FleetTwin |
|---|---|---|---|
| `cell` | intero 0..C−1 | indice dell'esagono in cui sta il veicolo (l'indice H3 è `cells[cell]`) | `state["cell"]` |
| `soc` | intero 0..1000 | batteria in millesimi (1000 = piena) | `state["soc"]` |
| `idle` | intero ≥ 0 | da quanti passi il veicolo è fermo senza corse | `state["idle"]` |
| `fault` | 0, 1, 2, 3 | 0 = sano; 1 = guasto riparabile sul posto; 2 = in officina; 3 = incidente, da recuperare | `state["fault"]` |
| `busy` | intero | passo fino al quale il veicolo è occupato (in corsa, o in carico sul furgone); ≤ passo attuale = libero | `state["busy"]` |

Con il mondo a 5 minuti c'è anche `trip_destination` (esagono di arrivo della corsa in corso, −1 se non in corsa): fa parte dello stato se la simulazione viene interrotta a metà corsa. A mezzanotte, con `busy` scaduto, è sempre −1.

Lo stato dell'**operatore** (esagono del furgone, batterie a bordo, libero/occupato) oggi non viene restituito. Per il "mese vero" non serve: ogni turno parte dal deposito.

## Come lo salviamo (proposta)

Nell'Archivio, dentro `grezzi.pt`, chiave `stato`: un dizionario con i cinque tensori, forma `[candidati, giornate, veicoli]`. **È già così** dal formato D v1.

Per passarlo in ingresso (il giorno dopo) serve un file piccolo, uno stato solo:

```
stato_flotta.npz
  formato_f: 1
  cells: lista degli indici H3 (per non confondere gli indici tra mondi diversi)
  cell, soc, idle, fault, busy: interi [V]
  trip_destination: interi [V] (facoltativo; −1 = nessuna corsa in corso)
  istante: "2026-11-05T00:00" (testo, facoltativo)
  origine: nome del run e del candidato da cui viene (testo, facoltativo)
```

## Fatto il 4/12 senza toccare FleetTwin

`ftrun/stato.py`: `salva`/`carica` (`stato_flotta.npz`), `a_mezzanotte` (passaggio al giorno dopo), `applica` (sostituisce `world.init`, che il Simulatore legge a inizio giornata). Il "mese vero" (`ftrun/mese.py`) lo usa già. Delle richieste sotto resta aperta solo la 3; la regola prudente adottata: un veicolo in corsa a mezzanotte viene messo nell'esagono di arrivo e resta occupato fino all'arrivo.

## Cosa serve dal Simulatore (Passo 2 / "mese vero")

1. **`load_world_model(..., stato_iniziale=...)`** (o equivalente): se gli passo i cinque tensori `[V]`, il mondo parte da lì invece che da `initial_fleet`. Controlli: `V` = `n_vehicles`, `cells` uguali a quelle del mondo, `soc` 0..1000, `fault` 0..3.
2. Confermare che **`idle` e `busy` sono in passi** e quindi dipendono da `step_seconds`: se cambia il passo tra un giorno e l'altro vanno riscalati (proposta: nel file F restano in passi, e chi lo legge li riscala, oppure si vieta di cambiare passo dentro un mese).
3. Confermare che a mezzanotte `busy` è sempre scaduto e `trip_destination` = −1 con i turni di oggi, oppure dirci cosa succede a una corsa iniziata alle 23:58.
4. Se è facile: restituire anche lo stato dell'operatore (`op_cell`, `op_free`, `batteries`), per completezza.

Niente di questo tocca il ciclo dell'operatore: cambia solo **da dove parte** la giornata.

## Storia

- v1 (4/12/2026): proposta, scritta leggendo `sim_batched.py` e `world.py` di fleettwin 2f878dd.
