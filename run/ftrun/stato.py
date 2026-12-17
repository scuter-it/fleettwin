"""Formato F · Stato della flotta: salvare, ricaricare, far ripartire una giornata da uno stato.

Lo stato è la fotografia di ogni veicolo: esagono (`cell`), batteria in millesimi (`soc`), passi
di fermo (`idle`), guasto (`fault`: 0 sano, 1 sul posto, 2 officina, 3 incidente), passo fino al
quale è occupato (`busy`). Il Simulatore lo restituisce a fine giornata e lo legge da `world.init`
a inizio giornata: qui non si tocca FleetTwin, si sostituisce solo `world.init`.

Passaggio di mezzanotte (da fine giornata a inizio della successiva), con T passi per giornata:
  - busy → max(busy − T, 0): gli orari assoluti si riportano al nuovo giorno (officina compresa);
  - un veicolo ancora in corsa a mezzanotte (busy > T, trip_destination ≥ 0) viene messo
    nell'esagono di arrivo: resta occupato fino all'arrivo, poi è disponibile lì;
  - idle, soc, fault restano come sono.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

FORMATO = 1
COLONNE = ("cell", "soc", "idle", "fault", "busy")


def a_mezzanotte(stato: dict, n_steps: int) -> dict:
    """Da uno stato di fine giornata (tensori [V]) allo stato di inizio della giornata dopo."""
    s = {k: stato[k].clone().to(torch.int64) for k in COLONNE}
    dest = stato.get("trip_destination")
    if dest is not None:
        in_corsa = (dest >= 0) & (stato["busy"] > n_steps)
        s["cell"] = torch.where(in_corsa, dest.to(torch.int64), s["cell"])
    s["busy"] = torch.clamp(s["busy"] - n_steps, min=0)
    return s


def estrai(stato_kmv: dict, k: int, m: int) -> dict:
    """Lo stato di un candidato k su una giornata m dai tensori [K, M, V] dell'Archivio."""
    out = {c: stato_kmv[c][k, m] for c in COLONNE}
    if stato_kmv.get("trip_destination") is not None:
        out["trip_destination"] = stato_kmv["trip_destination"][k, m]
    return out


def controlla(stato: dict, cells: list, n_vehicles: int) -> None:
    for c in COLONNE:
        if c not in stato or stato[c].shape != (n_vehicles,):
            raise ValueError(f"stato: manca {c!r} o non ha {n_vehicles} veicoli")
    C = len(cells)
    if (stato["cell"] < 0).any() or (stato["cell"] >= C).any():
        raise ValueError("stato: esagono fuori dalla mappa")
    if (stato["soc"] < 0).any() or (stato["soc"] > 1000).any():
        raise ValueError("stato: soc fuori da 0..1000")
    if (stato["fault"] < 0).any() or (stato["fault"] > 3).any():
        raise ValueError("stato: fault fuori da 0..3")
    if (stato["idle"] < 0).any() or (stato["busy"] < 0).any():
        raise ValueError("stato: idle e busy devono essere ≥ 0")


def salva(percorso: Path, stato: dict, cells: list, *, istante: str = "", origine: str = "") -> Path:
    percorso = Path(percorso)
    dati = {c: stato[c].cpu().numpy().astype(np.int64) for c in COLONNE}
    np.savez(percorso, formato_f=np.array(FORMATO), cells=np.array(list(cells)),
             istante=np.array(istante), origine=np.array(origine), **dati)
    return percorso


def carica(percorso: Path, cells: list, n_vehicles: int) -> dict:
    """Legge stato_flotta.npz e controlla che sia dello stesso mondo."""
    with np.load(Path(percorso), allow_pickle=False) as z:
        if int(z["formato_f"]) != FORMATO:
            raise ValueError(f"stato_flotta: formato F {int(z['formato_f'])}, atteso {FORMATO}")
        if list(z["cells"]) != list(cells):
            raise ValueError("stato_flotta: gli esagoni non sono quelli del mondo")
        stato = {c: torch.from_numpy(z[c].astype(np.int64)) for c in COLONNE}
    controlla(stato, cells, n_vehicles)
    return stato


def applica(world, stato: dict) -> None:
    """Fa ripartire il mondo da `stato` (sostituisce world.init; FleetTwin non viene toccato)."""
    controlla(stato, world.cells, world.n_vehicles)
    world.init = {c: stato[c].clone().to(torch.int64) for c in COLONNE}
