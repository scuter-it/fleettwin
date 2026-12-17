"""L'unico punto in cui fleettwin-run parla con FleetTwin e city-mapper.

Trasforma una Scheda (formato C) negli oggetti di FleetTwin: configurazioni, mondo, piani,
e lancia il Simulatore. Quando cambia l'interfaccia di FleetTwin, si aggiorna
solo questo file. Verificato contro fleettwin 629821c (4/12/2026, sera).
"""

from __future__ import annotations

import datetime
import subprocess
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.kpi import Economics
from fleettwin.plans import BASELINE, plan_arrays, plan_grid
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world_model import load_world_model

from ftrun import richiede
from .scheda import (GUASTI, MAI_SPOSTARE_ORE, PIANO_DI_OGGI, TEMPI, Scheda, date_del_file,
                     percorso_riferimento)
from .stato import carica as carica_stato

FLEETTWIN_VERIFICATO = "629821c"


# Il contratto con fleettwin, controllato una volta sola: meglio fermarsi qui che a meta'
# di un giro da venti minuti sul cluster. L'elenco sta in ftrun/richiede.py.
richiede.controlla()


def versione_git(modulo) -> str:
    """Commit corto del repository che contiene `modulo`, o '?' se non è un repository."""
    try:
        radice = Path(modulo.__file__).resolve().parent.parent
        out = subprocess.run(["git", "-C", str(radice), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "?"
    except Exception:
        return "?"


def file_scenario(scheda: Scheda) -> Path:
    m = scheda["mondo"]
    if m["generatore"] != "file":
        raise NotImplementedError("Generatore 'pytorch' non ancora disponibile (Passo 1): usare 'file'")
    return Path(m["modello_citta"]).expanduser() / f"{m['scenario']['nome_file']}.npz"


def _impostati(blocco: dict | None, mappa: dict) -> dict:
    """Le voci della Scheda non null, tradotte nei nomi dei campi di FleetTwin."""
    return {mappa[k]: v for k, v in (blocco or {}).items() if v is not None}


def piano_di_oggi(scheda: Scheda):
    """Il piano di oggi: il baseline di FleetTwin, oppure quello descritto in candidati.piano_di_oggi."""
    campi = _impostati(scheda["candidati"].get("piano_di_oggi"), PIANO_DI_OGGI)
    if not campi:
        return BASELINE
    if campi.get("relocate_idle_hours") == "mai":
        campi["relocate_idle_hours"] = MAI_SPOSTARE_ORE
    if "relocation_target" in campi:
        campi["relocation_target"] = {"centro": 0, "domanda": 1, "zone_bonus": 2}[campi["relocation_target"]]
    return replace(BASELINE, **campi)                     # si chiama sempre "baseline"


def regole_della_griglia() -> tuple:
    """Le voci del piano che la griglia di FleetTwin fa variare: le θ libere.

    Oggi sono quattro: cambio facoltativo, ore di fermo, destinazione, priorità. Si ricavano dalla
    griglia stessa invece di scriverle a mano: se FleetTwin aggiunge una regola alla griglia, quella
    smette da sola di essere copiata dal piano di oggi.
    """
    g = plan_grid()
    return tuple(f.name for f in fields(BASELINE)
                 if f.name != "name" and len({getattr(p, f.name) for p in g}) > 1)


def griglia(oggi) -> list:
    """Il piano di oggi e le 35 varianti della griglia, tutte con gli stessi vincoli (SIM 2, 11/12).

    Una variante cambia solo le regole della griglia; il resto lo prende dal piano di oggi: il tetto
    agli spostamenti per turno, la soglia del cambio obbligatorio, i raggi. Prima le varianti restavano
    sui valori di FleetTwin, senza tetto, e potevano vincere spostando più veicoli di quanti l'operatore
    ne sposta davvero. Con `piano_di_oggi: null` il piano di oggi è il baseline e non cambia nulla.
    """
    libere = set(regole_della_griglia())
    fisse = {f.name: getattr(oggi, f.name) for f in fields(oggi) if f.name != "name" and f.name not in libere}
    out = [oggi]
    for p in plan_grid()[1:]:
        try:
            out.append(replace(p, **fisse))
        except ValueError as e:
            raise ValueError(f"candidati.piano_di_oggi: la variante {p.name}, con i vincoli del piano di oggi, "
                             f"non è un piano valido ({e})") from None
    return out


def piani(scheda: Scheda) -> list:
    """I candidati: il piano di oggi (baseline) è sempre il primo; le varianti hanno i suoi stessi vincoli."""
    scelta = scheda["candidati"]["piani"]
    oggi = piano_di_oggi(scheda)
    if scelta == "baseline":
        return [oggi]
    tutti = griglia(oggi)                 # piano di oggi + 35 varianti
    if scelta == "griglia36":
        return tutti
    per_nome = {p.name: p for p in tutti}
    return [oggi] + [per_nome[n] for n in scelta if n != "baseline"]


def layouts(scheda: Scheda, world) -> list:
    """I layout dati come candidati (candidati.layout = lista di file F): [(nome, cell [V]), ...]. 'osservato' = []."""
    scelta = scheda["candidati"]["layout"]
    if scelta == "osservato":
        return []
    out = []
    for f in scelta:
        f = percorso_riferimento(f)
        stato = carica_stato(f, world.cells, world.n_vehicles)
        out.append((f.stem, stato["cell"]))
    return out


def modalita(scheda: Scheda) -> dict:
    """`mode=` per il motore a lotti, dalla Scheda. Vuoto se la Scheda non lo dice o se questo FleetTwin
    dice. I numeri non cambiano, cambia solo quanto la GPU aspetta l'host: che la voce esista
    lo garantisce `ftrun.richiede`, controllato all'import."""
    scelta = scheda["esecuzione"].get("modalita_motore")
    return {"mode": scelta} if scelta else {}


def configurazioni(scheda: Scheda) -> tuple:
    fl, op, g = scheda["flotta"], scheda["operatore"], scheda["mondo"]["giornate"]
    fleet = FleetConfig(n_vehicles=fl["veicoli"],
                        consumption_permille_per_km=fl["consumo_permille_km"],
                        min_rentable_permille=fl["soglia_noleggio_permille"],
                        **_impostati(fl.get("guasti_per_corsa"), GUASTI))
    ops = replace(OpsConfig(), shifts=tuple((float(a), float(b)) for a, b in op["turni"]),
                  battery_capacity=op["batterie_furgone"], **_impostati(op.get("tempi"), TEMPI))
    giorni = op.get("giorni_lavorati")
    if giorni is not None:
        ops = replace(ops, shift_weekdays=tuple(int(d) for d in giorni))
    city = CityConfig()
    anelli = scheda["mondo"].get("anelli_a_piedi") or 0
    if anelli:
        if "walk_rings" not in CityConfig.__dataclass_fields__:
            raise NotImplementedError("mondo.anelli_a_piedi: questo FleetTwin non ha walk_rings "
                                      "(unito in main il 4/12, aggiornalo)")
        city = replace(city, walk_rings=int(anelli))
        pp = scheda["mondo"].get("probabilita_a_piedi")
        if pp is not None:
            if "walk_probability" not in CityConfig.__dataclass_fields__:
                raise NotImplementedError("mondo.probabilita_a_piedi: questo FleetTwin non ha walk_probability "
                                          "(unito in main il 4/12, aggiornalo)")
            city = replace(city, walk_probability=float(pp))
    if not g.get("rumore_fleettwin", True):
        # Spegne il ±30% casuale sulla domanda e l'evento serale che FleetTwin aggiunge oggi.
        city = replace(city, demand_levels=(1.0,), event_probability=0.0)
    return fleet, ops, city


def economia(scheda: Scheda) -> Economics | None:
    ec = scheda["obiettivo"]["economia"]
    if ec["ricavo_per_corsa"] is None:
        return None
    return Economics(ec["ricavo_per_corsa"], ec["costo_ora_turno"] or 0.0, ec["costo_km_furgone"] or 0.0)


@dataclass
class Esito:
    """Quello che il Simulatore restituisce, più quanto ci ha messo."""

    world: object
    candidati: list            # nomi dei piani, baseline per primo
    giornate: torch.Tensor     # id degli scenari
    kpi: dict                  # 12 contatori, tensori [K, M]
    stato: dict | None         # stato finale per veicolo, tensori [K, M, V]
    perse_ora_esagono: torch.Tensor | None  # [K, M, H, C] richieste perse
    secondi: float


def indice_prima_data(scheda: Scheda) -> int | None:
    """La posizione di `mondo.giornate.prima_data` nell'asse dei giorni del file, o None se non si usa."""
    prima = scheda["mondo"]["giornate"].get("prima_data")
    if not prima:
        return None
    date = date_del_file(file_scenario(scheda))
    if date is None:
        raise NotImplementedError(f"{file_scenario(scheda).name}: nessun asse dei giorni "
                                  "(serve un file prodotto con `scm.behavior days`)")
    if prima not in date:
        raise NotImplementedError(f"prima_data {prima} non è tra le date del file ({date[0]} … {date[-1]})")
    return date.index(prima)


def costruisci_mondo(scheda: Scheda, giorno: int = 0):
    """Il mondo di FleetTwin per questa Scheda. Con `mondo.giornate.prima_data`, `giorno` è
    lo scarto in giorni da quella data: il giorno 0 è prima_data, il giorno 1 quello dopo."""
    fleet, ops, city = configurazioni(scheda)
    g, ex = scheda["mondo"]["giornate"], scheda["esecuzione"]
    primo = indice_prima_data(scheda)
    giorno_settimana, extra = g["giorno_settimana"], {}
    if primo is not None:
        extra = {"use_days": True, "first_day": primo + giorno}
        # Il giorno della settimana viene dalla data vera, non da `mondo.giornate.giorno_settimana`:
        # con l'asse dei giorni la Scheda dà la data di partenza, e il calendario lo sa il file. Senza
        # questo, nel mese ogni giorno restava il giorno della settimana del primo e l'operatore non
        # si fermava mai nel fine settimana (trovato dal giro totale del 7/12).
        data = date_del_file(file_scenario(scheda))[primo + giorno]
        giorno_settimana = datetime.date.fromisoformat(str(data)).weekday()
        quante = g.get("giornate_come_scenari")
        if quante:
            extra["scenario_days"] = int(quante)
    return load_world_model(file_scenario(scheda), fleet, ops, city,
                            days=g["giorni_di_fila"], step_seconds=ex["passo_secondi"],
                            scenario_seed=ex["seme"], start_weekday=giorno_settimana, **extra)




def simula(scheda: Scheda) -> Esito:
    world = costruisci_mondo(scheda)
    lista = piani(scheda)
    ex = scheda["esecuzione"]
    giornate = torch.arange(scheda["mondo"]["giornate"]["numero"])
    per_esagono = bool(ex.get("per_esagono", True))
    arrays = plan_arrays(lista, step_seconds=world.step_seconds)
    t0 = time.perf_counter()
    if ex["motore"] == "reference":
        K, M = len(lista), len(giornate)
        kpi = {n: torch.zeros((K, M), dtype=torch.int64) for n in KPI_NAMES}
        for k in range(K):
            piano = {n: a[k] for n, a in arrays.items()}
            for j, m in enumerate(giornate):
                res = simulate_reference(world, piano, int(m))
                for n in KPI_NAMES:
                    kpi[n][k, j] = res["kpi"][n]
        stato, perse = None, None
    else:
        out = simulate_batched(world, arrays, giornate, device=ex["dispositivo"],
                               track_spatial=per_esagono, **modalita(scheda))
        kpi, stato = out["kpi"], out["state"]
        perse = out.get("lost_by_hour_cell")
    return Esito(world=world, candidati=[p.name for p in lista], giornate=giornate, kpi=kpi,
                 stato=stato, perse_ora_esagono=perse, secondi=time.perf_counter() - t0)
