"""Mesi scritti a mano per le prove del Valutatore: niente Modello città, niente simulazione, niente GPU.

Un mese finto ha tutto quello che `ftrun.mese` lascia nell'Archivio e che i Valutatori leggono — mese.json,
mese.csv con i dodici contatori e gli indici derivati, scheda.yaml con i semi, gli stati — con numeri
scelti perché i conti tornino a mano. Nessun numero viene dai nostri dati: questo file sale su Leonardo.
"""

from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import yaml

VEICOLI, ESAGONI, PASSO_S, PASSI = 60, 20, 300, 288
ORE_TURNO, RICHIESTE = 4.0, 90
LAVORATI = (0, 1, 2, 3, 4)                       # dal lunedì al venerdì
PRIMO = date(2026, 6, 1)                         # un lunedì
CONTATORI = ("requests", "served", "lost", "swaps", "repairs", "relocated", "recovered", "reloads", "jobs",
             "op_m", "low_battery_steps", "in_service_steps")
DERIVATE = ("moved_per_shift_h", "interventions_per_shift_h", "service_rate", "op_km", "low_battery_vh", "turnover")


def _celle():
    """Venti esagoni veri intorno al Duomo, se c'è h3; altrimenti nessuno (e il conto in euro non gira)."""
    try:
        import h3
    except ImportError:
        return None
    return np.array(sorted(h3.grid_ring(h3.latlng_to_cell(45.4642, 9.19, 8), 4))[:ESAGONI])


def riga(corse: int, lavorato: bool, in_servizio: float = 0.9, spostati: int = 2, cambi: int = 4) -> dict:
    """Una giornata di una traiettoria. Nei giorni senza turno l'operatore non fa niente e il furgone sta fermo."""
    spostati, cambi = (spostati, cambi) if lavorato else (0, 0)
    ore = ORE_TURNO if lavorato else 1e-9        # come `max(world.shift_hours, 1e-9)` in fleettwin.kpi
    passi_servizio = int(VEICOLI * PASSI * in_servizio)
    bassa = 24
    k = {"requests": RICHIESTE, "served": corse, "lost": RICHIESTE - corse, "swaps": cambi, "repairs": 0,
         "relocated": spostati, "recovered": 0, "reloads": 0, "jobs": spostati + cambi,
         "op_m": 30000 if lavorato else 0, "low_battery_steps": bassa, "in_service_steps": passi_servizio}
    d = {"moved_per_shift_h": spostati / ore, "interventions_per_shift_h": (spostati + cambi) / ore,
         "service_rate": corse / RICHIESTE, "op_km": k["op_m"] / 1000, "low_battery_vh": bassa * PASSO_S / 3600,
         "turnover": corse / (passi_servizio * PASSO_S / 86400)}
    return {**k, **{n: round(v, 6) for n, v in d.items()}}


def mese(cartella: Path, nome: str = "finto", seme: int = 1, corse_gemello=33, corse_oggi=30, giorni: int = 14,
         esagoni_fine: int = 18, con_date: bool = True, in_servizio=(0.9, 0.9), senza=(), giornata_vera=None,
         **scheda_in_piu) -> Path:
    """Scrive un mese finto in `cartella`. `corse_*` è un numero (uguale ogni giorno) o una lista, giorno per
    giorno. `in_servizio` è la quota di passi-veicolo in servizio delle due traiettorie. `senza` toglie delle
    colonne da mese.csv, per provare che una voce che manca resta «non disponibile». `giornata_vera` è il
    seme della giornata vera: senza, 1000 × seme, così due mesi finti non hanno mai una giornata in comune."""
    cartella = Path(cartella)
    giornata_vera = 1000 * seme if giornata_vera is None else giornata_vera
    (cartella / "stati").mkdir(parents=True)
    celle = _celle()

    def stato(file, occupati, con_celle=False):
        altro = {"cells": celle} if con_celle and celle is not None else {}
        np.savez(cartella / "stati" / file, cell=np.arange(VEICOLI) % occupati, soc=np.full(VEICOLI, 600),
                 fault=np.zeros(VEICOLI, dtype=int), busy=np.zeros(VEICOLI, dtype=int), **altro)

    stato("giorno_00_inizio.npz", ESAGONI, con_celle=True)
    per_giorno = {t: (list(c) if isinstance(c, (list, tuple)) else [c] * giorni)
                  for t, c in (("gemello", corse_gemello), ("oggi", corse_oggi))}
    date_vere = [(PRIMO + timedelta(days=g)).isoformat() for g in range(giorni)]
    colonne = [c for c in ("run", "giorno", "data", "traiettoria", "candidato", "giornata", *CONTATORI, *DERIVATE)
               if c not in senza]
    with open(cartella / "mese.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colonne, extrasaction="ignore")
        w.writeheader()
        for g in range(giorni):
            lavorato = (PRIMO + timedelta(days=g)).weekday() in LAVORATI
            for i, t in enumerate(("gemello", "oggi")):
                if con_date or g + 1 == giorni:      # gli stati di mezzo servono solo al conto in euro
                    stato(f"giorno_{g + 1:02d}_{t}.npz", esagoni_fine if g + 1 == giorni else ESAGONI)
                w.writerow({"run": nome, "giorno": g + 1, "data": date_vere[g] if con_date else "", "traiettoria": t,
                            "candidato": "baseline", "giornata": giornata_vera + g + 1,
                            **riga(per_giorno[t][g], lavorato, in_servizio[i])})
    (cartella / "mese.json").write_text(json.dumps(
        {"formato_mese": 2, "run": nome, "giorni": giorni, "candidati": ["baseline"], "versioni_di_domani": 4,
         "metrica": "service_rate", "secondi": 1.0, "date": date_vere if con_date else None,
         "versioni": {"fleettwin": "finto", "fleettwin_run": "finto"},
         "spostamenti_notturni": {"tetto": None, "per_giorno": [0] * giorni, "totale": 0, "token": 0}}))
    scheda = {"nome": nome, "mondo": {"scenario": {"month": 6}},
              "flotta": {"veicoli": VEICOLI, "soglia_noleggio_permille": 100},
              "operatore": {"turni": [[18, 4]], "giorni_lavorati": list(LAVORATI)},
              "mese": {"giorni": giorni, "seme_giornata_vera": giornata_vera, "seme_notte": 100_000 * seme}}
    for k, v in scheda_in_piu.items():
        scheda.setdefault(k, {}).update(v) if isinstance(v, dict) else scheda.__setitem__(k, v)
    (cartella / "scheda.yaml").write_text(yaml.safe_dump(scheda, allow_unicode=True, sort_keys=False))
    return cartella
