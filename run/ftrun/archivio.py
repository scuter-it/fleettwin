"""Formato D · Archivio: scrive tutti i risultati grezzi di un run (vedi docs/formati/D-archivio.md).

Cartella <archivio>/<nome_run>/ con:
  scheda.yaml      la Scheda usata, così com'era
  run.json         versioni del codice, file dello scenario, tempi, dimensioni, avvisi
  risultati.csv    una riga per candidato × giornata: contatori grezzi + metriche derivate
  riassunto.csv    una riga per candidato: media, 10° e 90° percentile (la tabella di oggi)
  esagoni.csv      una riga per candidato × esagono: veicoli a inizio e fine giornata, richieste perse
  grezzi.pt        i tensori così come escono dal Simulatore, per il Valutatore
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

import fleettwin
from fleettwin.kpi import derived, metrics
from fleettwin.sim_reference import KPI_NAMES

from . import adattatore
from .scheda import Scheda

FORMATO = 1
ARCHIVIO_PREDEFINITO = Path("~/FleetTwin_dati/archivio").expanduser()


def _sha256(percorso: Path) -> str:
    h = hashlib.sha256()
    with open(percorso, "rb") as f:
        for blocco in iter(lambda: f.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()[:16]


def _scrivi_csv(percorso: Path, intestazione: list, righe) -> None:
    with open(percorso, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(intestazione)
        w.writerows(righe)


def scrivi(scheda: Scheda, esito: adattatore.Esito, archivio: Path | None = None,
           sovrascrivi: bool = False) -> Path:
    """Scrive la cartella del run e ne restituisce il percorso."""
    archivio = Path(archivio or ARCHIVIO_PREDEFINITO).expanduser()
    cartella = archivio / scheda.nome
    if cartella.exists() and not sovrascrivi:
        raise FileExistsError(f"{cartella} esiste già: scegliere un altro nome o usare --sovrascrivi")
    cartella.mkdir(parents=True, exist_ok=True)
    world, K, M = esito.world, len(esito.candidati), len(esito.giornate)
    econ = adattatore.economia(scheda)
    der = derived(esito.kpi, world, econ)
    nomi_metriche = [k for k, _ in metrics(econ)]
    derivate_csv = [n for n in nomi_metriche if n not in KPI_NAMES]   # 'lost' è già tra i contatori grezzi

    # scheda.yaml
    (cartella / "scheda.yaml").write_text(yaml.safe_dump(scheda.dati, allow_unicode=True, sort_keys=False))

    # risultati.csv: candidato × giornata
    intestazione = ["run", "candidato", "giornata", *KPI_NAMES, *derivate_csv]
    righe = []
    for k, nome in enumerate(esito.candidati):
        for j, m in enumerate(esito.giornate.tolist()):
            righe.append([scheda.nome, nome, m,
                          *(int(esito.kpi[n][k, j]) for n in KPI_NAMES),
                          *(round(float(der[n][k, j]), 6) for n in derivate_csv)])
    _scrivi_csv(cartella / "risultati.csv", intestazione, righe)

    # riassunto.csv: candidato, media / p10 / p90 per metrica
    intestazione = ["run", "candidato", "giornate"]
    for n in nomi_metriche:
        intestazione += [f"{n}_media", f"{n}_p10", f"{n}_p90"]
    righe = []
    for k, nome in enumerate(esito.candidati):
        r = [scheda.nome, nome, M]
        for n in nomi_metriche:
            x = der[n][k]
            r += [round(float(x.mean()), 6), round(float(torch.quantile(x, 0.1)), 6),
                  round(float(torch.quantile(x, 0.9)), 6)]
        righe.append(r)
    _scrivi_csv(cartella / "riassunto.csv", intestazione, righe)

    # esagoni.csv: candidato × esagono (medie sulle giornate)
    per_esagono = esito.stato is not None
    if per_esagono:
        C = world.n_cells
        inizio = torch.bincount(world.init["cell"], minlength=C)               # [C], uguale per tutti
        fine = torch.zeros(K, C, dtype=torch.float64)
        for k in range(K):
            for j in range(M):
                fine[k] += torch.bincount(esito.stato["cell"][k, j], minlength=C)
        fine /= M
        perse = None
        if esito.perse_ora_esagono is not None:
            perse = esito.perse_ora_esagono.double().sum(2).mean(1)             # [K, C]
        intestazione = ["run", "candidato", "h3", "veicoli_inizio", "veicoli_fine_media"]
        if perse is not None:
            intestazione.append("richieste_perse_media")
        righe = []
        for k, nome in enumerate(esito.candidati):
            for c, h3 in enumerate(world.cells):
                r = [scheda.nome, nome, h3, int(inizio[c]), round(float(fine[k, c]), 4)]
                if perse is not None:
                    r.append(round(float(perse[k, c]), 4))
                righe.append(r)
        _scrivi_csv(cartella / "esagoni.csv", intestazione, righe)

    # grezzi.pt
    grezzi = {"formato": FORMATO, "candidati": esito.candidati, "giornate": esito.giornate,
              "kpi": esito.kpi, "stato": esito.stato, "perse_ora_esagono": esito.perse_ora_esagono,
              "layout_iniziale": world.init["cell"], "esagoni": list(world.cells),
              "derivate": {n: der[n] for n in nomi_metriche}}
    torch.save(grezzi, cartella / "grezzi.pt")

    # run.json
    scenario = adattatore.file_scenario(scheda)
    info = {
        "formato_archivio": FORMATO,
        "run": scheda.nome,
        "quando": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versioni": {
            "fleettwin": adattatore.versione_git(fleettwin),
            "fleettwin_verificato_con": adattatore.FLEETTWIN_VERIFICATO,
            "fleettwin_run": adattatore.versione_git(__import__("ftrun")),
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "scenario": {"file": str(scenario), "sha256": _sha256(scenario)},
        "dimensioni": {"candidati": K, "giornate": M, "esagoni": world.n_cells,
                       "veicoli": world.n_vehicles, "passi": world.n_steps},
        "esecuzione": {"motore": scheda["esecuzione"]["motore"], "dispositivo": scheda["esecuzione"]["dispositivo"],
                       "secondi_simulazione": round(esito.secondi, 3), "per_esagono": per_esagono,
                       "ore_turno_per_giornata": world.shift_hours},
        "rumore_fleettwin": bool(scheda["mondo"]["giornate"].get("rumore_fleettwin", True)),
        "avvisi_scheda": scheda.avvisi,
        "non_applicato": ["vincoli", "obiettivo.traguardo", "mondo.scenario.esagoni_chiusi"],
        "file": ["scheda.yaml", "run.json", "risultati.csv", "riassunto.csv",
                 *(["esagoni.csv"] if per_esagono else []), "grezzi.pt"],
    }
    (cartella / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return cartella


def leggi_run(cartella: Path) -> dict:
    """Legge run.json e grezzi.pt di un run archiviato."""
    cartella = Path(cartella).expanduser()
    info = json.loads((cartella / "run.json").read_text())
    grezzi = torch.load(cartella / "grezzi.pt", weights_only=False)
    return {"info": info, "grezzi": grezzi, "cartella": cartella}
