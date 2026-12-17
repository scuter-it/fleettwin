"""Formato B · Giornate — versione 2: quello che il Generatore di giornate consegna al Simulatore.

Due blocchi, separati perché cambiano con ritmi diversi:

  * la **Città**: tabelle fisse per tutto il run (esagoni, distanze del furgone, destinazioni,
    durate dei viaggi). Una volta per run.
  * la **Giornata**: la domanda attesa di una data precisa, ogni 5 minuti per esagono, già con il
    meteo e il calendario di quel giorno. Una per giorno.

Il Simulatore (FleetTwin) le riceve in memoria come dizionari di tensori; su file sono `.npz` con
le stesse chiavi (per gli esempi, i test e il Generatore "file" di oggi). Questo modulo:

  * controlla i due blocchi (`controlla_citta`, `controlla_giornata`);
  * li ricava dal file di scenario di oggi (`citta_da_scenario`, `giornata_da_scenario`), così
    la catena gira anche prima del Generatore in PyTorch;
  * costruisce un mondo FleetTwin di un giorno da Città + Giornata (`mondo`), senza toccare FleetTwin;
  * scrive i file di esempio (`esempio`).

Riga di comando:  python -m ftrun.formato_b controlla <citta.npz> [<giornata.npz>]
                  python -m ftrun.formato_b esempio  [cartella]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h3
import torch

import fleettwin.world as fw
from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.npz import read_npz, write_npz
from fleettwin.world import World, fault_thresholds, initial_fleet, shift_tables
from fleettwin.world_model import timed_tables, validate_timed

try:                                                   # Modello città schema 4 (cattura degli utenti), dal 7/12
    from fleettwin.world_model import SCHEMA_VERSIONS
except ImportError:                                    # FleetTwin che conosce solo lo schema 3
    from fleettwin.world_model import SCHEMA_VERSION
    SCHEMA_VERSIONS = (SCHEMA_VERSION,)

FORMATO_B = 2               # versione scritta sui file nuovi
FORMATI_B = (1, 2)          # versioni lette. La 1 non porta `cattura_utenti`: vale 1, cioè "servito se c'è un veicolo"
FASCE = 288                 # fasce da 5 minuti in un giorno
F64, I64 = torch.float64, torch.int64

# Città: campi obbligatori e facoltativi. "usato" = FleetTwin lo legge oggi; "ignorato" = FleetTwin
# non lo usa (problema M2): resta nel file come documentazione finché non si decide campo per campo.
CITTA_OBBLIGATORI = ("cells", "centre_cell", "in_centre", "depot", "workshop", "event_cells",
                     "van_distance_m", "van_travel_s", "od", "trip_distance_m", "trip_duration_s")
CITTA_FACOLTATIVI_USATI = ("features", "feature_names", "source_json", "cattura_utenti")
CITTA_FACOLTATIVI_IGNORATI = ("cell_latlng", "event_names", "service_area", "damage_rate", "not_found_rate",
                              "volt_per_km", "bonus_pct", "bonus_kappa", "bonus_transform",
                              "od_alts", "od_utility_base", "latent_requests_hourly")

GIORNATA_OBBLIGATORI = ("data", "lam", "od_band_by_slot")
GIORNATA_FACOLTATIVI = ("giorno_settimana", "festivo", "pioggia_mm", "temp_max_c", "initial_vehicles",
                        "evento_esagono", "evento_fascia_inizio", "evento_fasce", "evento_richieste")


def _t(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def _forma(d: dict, nome: str, forma: tuple, errori: list) -> bool:
    v = d.get(nome)
    if not isinstance(v, torch.Tensor):
        errori.append(f"{nome}: manca o non è una tabella")
        return False
    if tuple(v.shape) != forma:
        errori.append(f"{nome}: forma {tuple(v.shape)}, attesa {forma}")
        return False
    return True


def controlla_citta(c: dict) -> list:
    """Errori del blocco Città (lista vuota = valido)."""
    e = []
    versione = int(_t(c.get("formato_b", -1)))
    if versione not in FORMATI_B:
        e.append(f"formato_b: attesa una fra {FORMATI_B}")
    for k in CITTA_OBBLIGATORI:
        if k not in c:
            e.append(f"{k}: manca")
    if e:
        return e
    cells = c["cells"]
    if not isinstance(cells, list) or not all(isinstance(x, str) for x in cells):
        return ["cells: deve essere una lista di indici H3 (stringhe)"]
    C = len(cells)
    if C < 2 or len(set(cells)) != C:
        e.append("cells: servono almeno due esagoni distinti")
    try:
        ris = {h3.get_resolution(x) for x in cells}
        if len(ris) != 1:
            e.append(f"cells: risoluzioni H3 diverse {sorted(ris)}")
    except Exception as ex:                                      # noqa: BLE001
        e.append(f"cells: indice H3 non valido ({ex})")
    for k in ("van_distance_m", "van_travel_s", "trip_distance_m"):
        _forma(c, k, (C, C), e)
    _forma(c, "in_centre", (C,), e)
    for k in ("od", "trip_duration_s"):
        v = c.get(k)
        if not isinstance(v, torch.Tensor) or v.ndim != 3 or v.shape[1:] != (C, C) or not len(v):
            e.append(f"{k}: attesa una tabella [n, {C}, {C}]")
    if isinstance(c.get("od"), torch.Tensor) and c["od"].ndim == 3 and c["od"].shape[1:] == (C, C):
        if not ((c["od"].to(F64).sum(dim=2) - 1).abs() <= 1e-9).all():
            e.append("od: ogni riga (esagono di partenza) deve sommare a 1")
    for k in ("centre_cell", "depot", "workshop"):
        v = c.get(k)
        if not isinstance(v, torch.Tensor) or v.ndim != 0 or not 0 <= int(v) < C:
            e.append(f"{k}: indice di esagono tra 0 e {C - 1}")
    ev = c.get("event_cells")
    if not isinstance(ev, torch.Tensor) or ev.ndim != 1 or not len(ev) or ((ev < 0) | (ev >= C)).any():
        e.append("event_cells: lista non vuota di indici di esagono")
    for k in ("service_area", "damage_rate", "not_found_rate", "bonus_pct"):
        if k in c:
            _forma(c, k, (C,), e)
    if "features" in c:
        f = c["features"]
        if not isinstance(f, torch.Tensor) or f.ndim != 2 or f.shape[0] != C:
            e.append(f"features: attesa una tabella [{C}, attributi]")
        elif "feature_names" in c and len(c["feature_names"]) != f.shape[1]:
            e.append("feature_names: deve avere un nome per ogni colonna di features")
    if "cattura_utenti" in c:
        q = _t(c["cattura_utenti"])
        if q.ndim != 0 or not 0.0 < float(q) <= 1.0:
            e.append("cattura_utenti: un numero solo, maggiore di 0 e non oltre 1")
        elif float(q) < 1.0 and versione < 2:
            e.append("cattura_utenti sotto 1 ha bisogno del formato B versione 2")
    for k in c:
        if k not in CITTA_OBBLIGATORI + CITTA_FACOLTATIVI_USATI + CITTA_FACOLTATIVI_IGNORATI + ("formato_b",):
            e.append(f"{k}: campo sconosciuto (aggiungerlo al formato, versione nuova)")
    return e


def controlla_giornata(g: dict, citta: dict) -> list:
    """Errori del blocco Giornata rispetto a una Città valida (lista vuota = valido)."""
    e = []
    if int(_t(g.get("formato_b", -1))) not in FORMATI_B:
        e.append(f"formato_b: attesa una fra {FORMATI_B}")
    for k in GIORNATA_OBBLIGATORI:
        if k not in g:
            e.append(f"{k}: manca")
    if e:
        return e
    C, n_bande = len(citta["cells"]), len(citta["od"])
    data = g["data"]
    if not isinstance(data, str) or len(data) != 10 or data[4] != "-" or data[7] != "-":
        e.append("data: stringa AAAA-MM-GG")
    if _forma(g, "lam", (FASCE, C), e):
        lam = g["lam"]
        if not lam.is_floating_point() or not torch.isfinite(lam).all() or (lam < 0).any():
            e.append("lam: numeri reali, finiti, non negativi (richieste attese per fascia ed esagono)")
        elif lam.sum() <= 0:
            e.append("lam: domanda nulla per tutto il giorno")
    if _forma(g, "od_band_by_slot", (FASCE,), e):
        b = g["od_band_by_slot"]
        if b.is_floating_point() or ((b < 0) | (b >= n_bande)).any():
            e.append(f"od_band_by_slot: interi tra 0 e {n_bande - 1} (indice nella tabella od della Città)")
    if "giorno_settimana" in g and not 0 <= int(_t(g["giorno_settimana"])) <= 6:
        e.append("giorno_settimana: 0 = lunedì … 6 = domenica")
    if "initial_vehicles" in g and _forma(g, "initial_vehicles", (C,), e):
        iv = g["initial_vehicles"]
        if (iv < 0).any() or iv.sum() <= 0:
            e.append("initial_vehicles: pesi non negativi con somma positiva")
    if "evento_esagono" in g:
        for k in ("evento_fascia_inizio", "evento_fasce", "evento_richieste"):
            if k not in g:
                e.append(f"{k}: manca (con evento_esagono servono tutti e quattro i campi dell'evento)")
        if not 0 <= int(_t(g["evento_esagono"])) < C:
            e.append("evento_esagono: indice di esagono")
    for k in g:
        if k not in GIORNATA_OBBLIGATORI + GIORNATA_FACOLTATIVI + ("formato_b",):
            e.append(f"{k}: campo sconosciuto (aggiungerlo al formato, versione nuova)")
    return e


# ---------------------------------------------------------------- dal file di scenario di oggi

def citta_da_scenario(src: dict) -> dict:
    """Il blocco Città ricavato da un file di scenario di city-mapper (schema 3, oppure 4 con `capture_q`).

    Schema 4: la domanda del file sono **utenti** per esagono, e un utente trova uno degli n veicoli
    del suo esagono con probabilità 1 - (1 - q)**n. Senza portarsi dietro q il Simulatore leggerebbe
    gli utenti come richieste già servite, cioè più del doppio della domanda vera, e senza errore."""
    schema = int(src.get("schema_version", -1))
    if schema not in SCHEMA_VERSIONS:
        raise ValueError(f"file di scenario: atteso uno schema fra {SCHEMA_VERSIONS}, trovato {schema}")
    if "vehicle_exponent" in src:
        raise ValueError("file di scenario con domanda per veicolo (`vehicle_exponent`): il formato B porta "
                         "utenti per esagono. Esportarlo con --per-vehicle --users oppure --capture-q")
    c = {"formato_b": torch.tensor(FORMATO_B)}
    if "capture_q" in src:
        c["cattura_utenti"] = torch.as_tensor(float(src["capture_q"]), dtype=F64)
    for k in CITTA_OBBLIGATORI + CITTA_FACOLTATIVI_USATI + CITTA_FACOLTATIVI_IGNORATI:
        if k in src:
            c[k] = src[k]
    return c


def giornata_da_scenario(src: dict, data: str, giorno_settimana: int) -> dict:
    """Il blocco Giornata ricavato dal file di oggi: la tabella feriale (0–4) o festiva (5–6)."""
    tipo = int(giorno_settimana >= 5)
    g = {"formato_b": torch.tensor(FORMATO_B), "data": data,
         "giorno_settimana": torch.tensor(giorno_settimana),
         "lam": src["lam_base"][tipo].to(F64), "od_band_by_slot": src["od_band_by_slot"][tipo].to(I64)}
    if "initial_vehicles" in src:
        g["initial_vehicles"] = src["initial_vehicles"]
    return g


# ---------------------------------------------------------------- Città + Giornata → mondo FleetTwin

def mondo(citta: dict, giornata: dict, fleet: FleetConfig = FleetConfig(), ops: OpsConfig = OpsConfig(),
          city: CityConfig = CityConfig(), *, step_seconds: int = 300, scenario_seed: int = 1,
          event_index: int = 0) -> World:
    """Un mondo FleetTwin di **un giorno** costruito da Città + Giornata, con le stesse tabelle che
    `load_world_model` costruisce da un file: le due righe feriale/festivo sono la stessa giornata."""
    err = controlla_citta(citta)
    if not err:
        err = controlla_giornata(giornata, citta)
    if err:
        raise ValueError("formato B: " + "; ".join(err))
    cells = citta["cells"]
    C = len(cells)
    lam = torch.stack([giornata["lam"], giornata["lam"]])
    bande = torch.stack([giornata["od_band_by_slot"], giornata["od_band_by_slot"]])
    validate_timed(lam, bande, citta["od"], citta["trip_distance_m"], citta["trip_duration_s"], C)
    giorno = int(_t(giornata.get("giorno_settimana", 0)))
    n_steps = 86400 // step_seconds
    event_cells = citta["event_cells"].long()
    tables = timed_tables(lam, bande, citta["od"], citta["trip_distance_m"], citta["trip_duration_s"],
                          city=city, fleet=fleet, n_steps=n_steps, step_seconds=step_seconds,
                          start_weekday=giorno, event_cell=int(event_cells[event_index]))
    attract = tables.pop("attract")
    shift_on, shift_start, shift_hours = shift_tables(ops, n_steps, step_seconds, True)
    centre = int(citta["centre_cell"])
    ring = torch.tensor([h3.grid_distance(cells[centre], c) for c in cells], dtype=I64)
    extra = {}
    fw.check_walk_rings(city)
    extra["neighbours"] = fw.neighbour_table(cells)
    q = float(_t(citta["cattura_utenti"])) if "cattura_utenti" in citta else 1.0
    if q < 1.0:
        extra["capture_q"] = q
        extra["capture_thr"] = fw.capture_thresholds(q, fleet.n_vehicles)
    src = citta.get("source_json")
    world = World(
        city=city, fleet=fleet, ops=ops, n_steps=n_steps, step_seconds=step_seconds,
        cells=cells, n_cells=C, ring=ring, in_centre=citta["in_centre"].bool(),
        depot=int(citta["depot"]), workshop=int(citta["workshop"]), event_cell=int(event_cells[event_index]),
        dist_m=citta["van_distance_m"].long().reshape(-1), travel_s=citta["van_travel_s"].long().reshape(-1),
        fault_thr=fault_thresholds(fleet), shift_on=shift_on, shift_start=shift_start,
        shift_hours=shift_hours, scenario_seed=scenario_seed,
        cell_features=citta.get("features"),
        feature_names=tuple(citta["feature_names"]) if "feature_names" in citta else (),
        event_cells=event_cells, source=json.loads(src) if isinstance(src, str) else None,
        **tables, **extra)
    world.init = initial_fleet(world, attract, giornata.get("initial_vehicles"))
    # Il contratto del World sta in fleettwin, uno per tutti e quattro i posti che ne
    # montano uno. Non cambia nessun numero: rifiuta un World che i motori non potrebbero
    # usare bene lo stesso, e dice quale campo e' sbagliato.
    fw.check_world(world)
    return world


# ---------------------------------------------------------------- file

def leggi(percorso) -> dict:
    return read_npz(Path(percorso).expanduser())


def scrivi(percorso, blocco: dict) -> None:
    write_npz(Path(percorso).expanduser(), **blocco)


def esempio(cartella) -> tuple:
    """Scrive B_citta_esempio.npz e B_giornata_esempio.npz: 7 esagoni veri di Milano, numeri finti ma
    nella forma giusta. Servono a provare un Generatore senza dati reali."""
    cartella = Path(cartella)
    cartella.mkdir(parents=True, exist_ok=True)
    centro = h3.latlng_to_cell(45.4642, 9.19, 8)
    cells = sorted(h3.grid_disk(centro, 1))
    C = len(cells)
    latlng = torch.tensor([h3.cell_to_latlng(c) for c in cells], dtype=F64)
    d = torch.cdist(latlng * torch.tensor([111_000.0, 78_000.0]), latlng * torch.tensor([111_000.0, 78_000.0]))
    van_m = (d * 1.3).round().long()
    od = torch.exp(-d / 1500.0)
    od = od / od.sum(dim=1, keepdim=True)
    g = torch.Generator().manual_seed(1)
    fascia = torch.arange(FASCE, dtype=F64) / 12.0                           # ora del giorno
    profilo = torch.exp(-((fascia - 18.0) / 3.0) ** 2) + 0.3 * torch.exp(-((fascia - 9.0) / 2.0) ** 2)
    lam = profilo[:, None] * torch.rand(1, C, generator=g, dtype=F64) * 0.05       # ~ 30 richieste al giorno
    citta = {
        "formato_b": torch.tensor(FORMATO_B), "cells": cells, "cell_latlng": latlng,
        "centre_cell": torch.tensor(cells.index(centro)), "in_centre": torch.tensor([c == centro for c in cells]),
        "depot": torch.tensor(0), "workshop": torch.tensor(0), "event_cells": torch.tensor([C - 1]),
        "event_names": ["Esempio"],
        "van_distance_m": van_m, "van_travel_s": (van_m / 5.0).round().long(),
        "od": torch.stack([od, od]), "trip_distance_m": (d + 700.0).to(F64),
        "trip_duration_s": torch.stack([(d + 700.0) / 4.2 * q for q in (0.8, 1.0, 1.3)]).to(F64),
        "features": torch.rand(C, 3, generator=g, dtype=F64), "feature_names": ["residential", "offices", "retail"],
        "service_area": torch.ones(C, dtype=torch.bool), "damage_rate": torch.full((C,), 0.03, dtype=F64),
        "not_found_rate": torch.full((C,), 0.005, dtype=F64), "volt_per_km": torch.tensor(0.19),
        "bonus_pct": torch.zeros(C, dtype=F64),
        "source_json": json.dumps({"esempio": True, "h3_resolution": 8, "nota": "numeri finti nella forma giusta"}),
    }
    giornata = {
        "formato_b": torch.tensor(FORMATO_B), "data": "2026-06-03", "giorno_settimana": torch.tensor(2),
        "festivo": torch.tensor(False), "pioggia_mm": torch.tensor(0.0), "temp_max_c": torch.tensor(27.0),
        "lam": lam, "od_band_by_slot": (torch.arange(FASCE) >= 144).long(),
        "initial_vehicles": torch.full((C,), 2.0, dtype=F64),
    }
    pc, pg = cartella / "B_citta_esempio.npz", cartella / "B_giornata_esempio.npz"
    scrivi(pc, citta)
    scrivi(pg, giornata)
    return pc, pg


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("controlla", "esempio"):
        print(__doc__)
        return 2
    if argv[0] == "esempio":
        pc, pg = esempio(argv[1] if len(argv) > 1 else "esempi/formati")
        print(f"scritti {pc} e {pg}")
        return 0
    citta = leggi(argv[1])
    err = controlla_citta(citta)
    print(f"Città {argv[1]}: " + ("valida" if not err else "ERRORI\n  " + "\n  ".join(err)))
    if len(argv) > 2 and not err:
        g = leggi(argv[2])
        err = controlla_giornata(g, citta)
        print(f"Giornata {argv[2]}: " + ("valida" if not err else "ERRORI\n  " + "\n  ".join(err)))
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
