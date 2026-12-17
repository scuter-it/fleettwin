"""Cosa `ftrun` chiede a `fleettwin`, dichiarato in un posto solo.

Perche' esiste. Prima erano cinque controlli sparsi fra `adattatore.py` e `formato_b.py`, e
ognuno nominava il RAMO in cui quella cosa era arrivata: "in main dal 4/12 sera",
"ramo feat/giornata-per-scenario". Un ramo unito in main un anno fa non dice piu' niente a
nessuno, e intanto il contratto fra i due pacchetti non stava scritto da nessuna parte: per
sapere cosa serviva bisognava leggere le cinque guardie.

Non e' un controllo di VERSIONE, e la differenza conta. `fleettwin.__version__` vale 0.1.0
da sempre e nessuno lo alza: un numero che non si muove non dice se una funzione c'e'. Qui
si guarda la cosa, non l'etichetta.

Il controllo gira una volta, quando si importa `ftrun.adattatore`. Se manca qualcosa si
ferma subito con l'elenco, invece di arrivarci in mezzo a un giro da venti minuti sul
cluster.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect

# (modulo, nome, parametro o None, a cosa serve, chi in una Scheda lo chiede)
RICHIESTE: tuple[tuple[str, str, str | None, str, str], ...] = (
    ("fleettwin.sim_batched", "simulate_batched", "mode",
     "scegliere come il motore a lotti parla con la GPU",
     "esecuzione.modalita_motore"),
    ("fleettwin.world_model", "load_world_model", "use_days",
     "leggere l'asse dei giorni del file delle giornate",
     "mondo.giornate.prima_data"),
    ("fleettwin.world_model", "load_world_model", "scenario_days",
     "dare una giornata vera a ogni scenario",
     "mondo.giornate.giornate_come_scenari"),
    ("fleettwin.world", "neighbour_table", None,
     "le corone a piedi intorno a un esagono",
     "cliente.cammina_al_massimo_m"),
    ("fleettwin.world", "check_walk_rings", None,
     "verificare che le corone a piedi siano quelle attese",
     "cliente.cammina_al_massimo_m"),
    ("fleettwin.world", "capture_thresholds", None,
     "servire solo una quota degli utenti che trovano un veicolo",
     "mondo.citta.cattura_utenti sotto 1"),
)


# (modulo, dataclass, campo, a cosa serve, chi in una Scheda lo chiede)
CAMPI: tuple[tuple[str, str, str, str, str], ...] = (
    ("fleettwin.config", "Policy", "max_relocations_per_shift",
     "mettere un tetto agli spostamenti per turno",
     "candidati.piano_di_oggi.spostamenti_massimi_per_turno"),
    ("fleettwin.config", "OpsConfig", "shift_weekdays",
     "far riposare l'operatore nei giorni non lavorati",
     "operatore.giorni_lavorati"),
)

# (modulo, dataclass, campo, valore, a cosa serve, chi lo chiede): un campo che c'e' ma che
# potrebbe non accettare quel valore. `relocation_target=2` e' cosi': il campo esiste da
# prima delle zone bonus.
VALORI: tuple[tuple[str, str, str, object, str, str], ...] = (
    ("fleettwin.config", "Policy", "relocation_target", 2,
     "spostare un veicolo nella zona bonus meno densa",
     "candidati.piano_di_oggi.destinazione_spostamento: zone_bonus"),
)


def mancanti() -> list[str]:
    """Le richieste che questo FleetTwin non soddisfa, descritte in italiano."""
    fuori = []
    for modulo, nome, parametro, serve, chiede in RICHIESTE:
        try:
            m = importlib.import_module(modulo)
        except ImportError:
            fuori.append(f"{modulo} non si importa — serve a {serve} ({chiede})")
            continue
        f = getattr(m, nome, None)
        if f is None:
            fuori.append(f"{modulo}.{nome} non c'e' — serve a {serve} ({chiede})")
        elif parametro and parametro not in inspect.signature(f).parameters:
            fuori.append(f"{modulo}.{nome} non accetta `{parametro}` — serve a {serve} ({chiede})")

    for modulo, classe, campo, serve, chiede in CAMPI:
        c = getattr(importlib.import_module(modulo), classe, None)
        if c is None or campo not in {f.name for f in dataclasses.fields(c)}:
            fuori.append(f"{modulo}.{classe} non ha il campo `{campo}` — serve a {serve} ({chiede})")

    for modulo, classe, campo, valore, serve, chiede in VALORI:
        c = getattr(importlib.import_module(modulo), classe, None)
        try:
            c(name="prova", **{campo: valore})
        except Exception:
            fuori.append(f"{modulo}.{classe} non accetta `{campo}={valore!r}` — serve a {serve} ({chiede})")
    return fuori


def controlla() -> None:
    fuori = mancanti()
    if fuori:
        elenco = "\n".join(f"  - {x}" for x in fuori)
        raise RuntimeError(
            "questo FleetTwin e' troppo vecchio per ftrun. Manca:\n" + elenco +
            "\nAggiorna il pacchetto `fleettwin` (pip install -e ../fleettwin-repo) e rilancia.\n"
            "L'elenco di cosa serve sta in ftrun/richiede.py.")
