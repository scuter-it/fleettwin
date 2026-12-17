"""Formato B: i file di esempio sono validi e simulabili; Città + Giornata ricavate dal file di oggi
danno al Simulatore lo stesso identico mondo di load_world_model (stessi numeri)."""

from pathlib import Path

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world_model import load_world_model

from ftrun import adattatore, formato_b
from ftrun.scheda import leggi

ESEMPI = Path(__file__).resolve().parent.parent / "esempi"
FLEET = FleetConfig(n_vehicles=10, initial_incidents=0, initial_workshop_faults=0, initial_onsite_faults=0)
OPS = OpsConfig(shifts=((18.0, 4.0),), battery_capacity=4)


def test_esempio_valido_e_simulabile(tmp_path):
    pc, pg = formato_b.esempio(tmp_path)
    citta, giornata = formato_b.leggi(pc), formato_b.leggi(pg)
    assert formato_b.controlla_citta(citta) == []
    assert formato_b.controlla_giornata(giornata, citta) == []
    world = formato_b.mondo(citta, giornata, FLEET, OPS)
    plan = {n: a[0] for n, a in plan_arrays([BASELINE]).items()}
    k = simulate_reference(world, plan, 0)["kpi"]
    assert k["requests"] > 0 and k["served"] + k["lost"] == k["requests"]


def test_esempio_in_repository_aggiornato():
    """I due file d'esempio del formato B, dove ci sono.

    Non stanno in git (`.gitignore`: `*.npz`) e non salgono su Leonardo: si fanno in casa con
    `python -m ftrun.formato_b esempio`. Dove mancano il test si salta invece di fallire.
    """
    pc, pg = ESEMPI / "formati" / "B_citta_esempio.npz", ESEMPI / "formati" / "B_giornata_esempio.npz"
    if not (pc.exists() and pg.exists()):
        pytest.skip("esempi del formato B assenti: si fanno con `python -m ftrun.formato_b esempio`")
    citta = formato_b.leggi(pc)
    assert formato_b.controlla_citta(citta) == []
    assert formato_b.controlla_giornata(formato_b.leggi(pg), citta) == []


def test_controlli_segnalano_gli_errori(tmp_path):
    pc, pg = formato_b.esempio(tmp_path)
    citta, giornata = formato_b.leggi(pc), formato_b.leggi(pg)
    rotta = dict(giornata, lam=giornata["lam"][:10])
    assert any("lam" in e for e in formato_b.controlla_giornata(rotta, citta))
    rotta = dict(giornata, od_band_by_slot=giornata["od_band_by_slot"] + 5)
    assert any("od_band_by_slot" in e for e in formato_b.controlla_giornata(rotta, citta))
    rotta = dict(giornata, campo_nuovo=torch.tensor(1))
    assert any("sconosciuto" in e for e in formato_b.controlla_giornata(rotta, citta))
    rotta = dict(citta)
    rotta["od"] = citta["od"] * 2
    assert any("od" in e for e in formato_b.controlla_citta(rotta))




# ---------------------------------------------------------------- versione 2: la cattura degli utenti

def test_cattura_utenti_nel_blocco_citta(tmp_path):
    """La Città porta `cattura_utenti`: un numero solo, fra 0 escluso e 1 compreso."""
    pc, _ = formato_b.esempio(tmp_path)
    citta = formato_b.leggi(pc)
    citta["cattura_utenti"] = torch.tensor(0.45, dtype=torch.float64)
    assert formato_b.controlla_citta(citta) == []
    for sbagliato in (0.0, -0.1, 1.5):
        citta["cattura_utenti"] = torch.tensor(sbagliato, dtype=torch.float64)
        assert any("cattura_utenti" in x for x in formato_b.controlla_citta(citta))
    citta["cattura_utenti"] = torch.tensor([0.45, 0.45], dtype=torch.float64)
    assert any("cattura_utenti" in x for x in formato_b.controlla_citta(citta))


def test_sotto_1_vuole_la_versione_2(tmp_path):
    """Un file vecchio (versione 1) con la cattura sotto 1 è un errore: la versione 1 vuol dire q = 1."""
    pc, _ = formato_b.esempio(tmp_path)
    citta = formato_b.leggi(pc)
    citta["formato_b"] = torch.tensor(1)
    citta["cattura_utenti"] = torch.tensor(0.45, dtype=torch.float64)
    assert any("versione 2" in x for x in formato_b.controlla_citta(citta))
    citta["cattura_utenti"] = torch.tensor(1.0, dtype=torch.float64)
    assert formato_b.controlla_citta(citta) == []          # la versione 1 resta leggibile


def test_citta_da_scenario_porta_q_e_rifiuta_la_domanda_per_veicolo():
    """Dal file di city-mapper: schema 4 porta `capture_q`, la domanda per veicolo non entra nel formato B."""
    finto = {"schema_version": 4, "capture_q": 0.45, "cells": ["a"], "centre_cell": 0}
    assert float(formato_b.citta_da_scenario(finto)["cattura_utenti"]) == 0.45
    assert int(formato_b.citta_da_scenario(finto)["formato_b"]) == 2
    with pytest.raises(ValueError, match="schema"):
        formato_b.citta_da_scenario({"schema_version": 9})
    with pytest.raises(ValueError, match="vehicle_exponent"):
        formato_b.citta_da_scenario({"schema_version": 3, "vehicle_exponent": 0.76})


def test_la_cattura_arriva_al_simulatore(tmp_path):
    """Il mondo costruito dal formato B porta la cattura dentro FleetTwin, e con q sotto 1 si serve di meno:
    la domanda del file sono utenti, non richieste già arrivate a un veicolo."""
    pc, pg = formato_b.esempio(tmp_path)
    citta, giornata = formato_b.leggi(pc), formato_b.leggi(pg)
    plan = {n: a[0] for n, a in plan_arrays([BASELINE]).items()}
    tutto = formato_b.mondo(citta, giornata, FLEET, OPS)
    assert tutto.capture_q == 1.0 and tutto.capture_thr is None
    k_tutto = simulate_reference(tutto, plan, 0)["kpi"]

    citta["cattura_utenti"] = torch.tensor(0.45, dtype=torch.float64)
    meta = formato_b.mondo(citta, giornata, FLEET, OPS)
    assert meta.capture_q == 0.45 and meta.capture_thr is not None
    k_meta = simulate_reference(meta, plan, 0)["kpi"]
    assert k_meta["requests"] == k_tutto["requests"]        # gli utenti sono gli stessi
    assert k_meta["served"] < k_tutto["served"]             # ma non tutti trovano il veicolo
