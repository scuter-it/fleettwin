"""shift_weekdays: l'operatore non lavora tutti i giorni.

A giugno 2026 l'operatore di Milano lavorava dal lunedì al venerdì, e nei dati veri tutti e otto i
sabati e le domeniche del mese hanno zero spostamenti e zero cambi batteria. Il Simulatore invece
gli dava un turno ogni giorno: il 36% di giornate di lavoro in più di quante ne avesse. Qui il
giorno di riposo non ha turno, quindi nessuno interviene e la flotta si consuma fino al lunedì.
"""

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world import build_world, shift_tables

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
SETTIMANA = 7 * 96          # sette giorni a passi di 15 minuti
LUN_VEN = (0, 1, 2, 3, 4)


def _ops(**kw):
    return OpsConfig(shifts=((18.0, 4.0),), battery_capacity=6, **kw)


def test_senza_maschera_nulla_cambia():
    """Il valore predefinito è None: un turno ogni giorno, esattamente come prima."""
    senza = shift_tables(_ops(), SETTIMANA, 900, True)
    tutti = shift_tables(_ops(shift_weekdays=tuple(range(7))), SETTIMANA, 900, True)
    assert torch.equal(senza[0], tutti[0]) and torch.equal(senza[1], tutti[1])
    assert senza[2] == tutti[2] == 28.0


def test_cinque_giorni_su_sette():
    on, start, ore = shift_tables(_ops(shift_weekdays=LUN_VEN), SETTIMANA, 900, True, start_weekday=0)
    assert int(start.sum()) == 5 and ore == 20.0
    # Sabato e domenica sono gli ultimi due giorni: lì non c'è nessun turno.
    assert not bool(on[5 * 96:].any())
    assert bool(on[:5 * 96].any())


def test_il_primo_giorno_della_settimana_sposta_i_riposi():
    """Partendo di sabato, i due giorni di riposo sono il primo e il secondo."""
    on, start, ore = shift_tables(_ops(shift_weekdays=LUN_VEN), SETTIMANA, 900, True, start_weekday=5)
    assert int(start.sum()) == 5 and ore == 20.0
    assert not bool(on[:2 * 96].any())
    assert bool(on[2 * 96:3 * 96].any())


def test_un_giorno_solo_rispetta_il_riposo():
    """Una giornata singola di sabato non ha turno: è così che il mese salta i fine settimana."""
    sabato = shift_tables(_ops(shift_weekdays=LUN_VEN), 96, 900, True, start_weekday=5)
    assert int(sabato[1].sum()) == 0 and sabato[2] == 0.0
    lunedi = shift_tables(_ops(shift_weekdays=LUN_VEN), 96, 900, True, start_weekday=0)
    assert int(lunedi[1].sum()) == 1 and lunedi[2] == 4.0


def test_giorni_lavorati_controllati():
    for cattivo in ((), (0, 0, 1), (7,), (-1,), (0, 9)):
        with pytest.raises(ValueError, match="shift_weekdays"):
            _ops(shift_weekdays=cattivo)


def _mondo(giorni_lavorati):
    return build_world(CityConfig(radius_rings=3, daily_requests=300.0),
                       FleetConfig(n_vehicles=30),
                       _ops(shift_weekdays=giorni_lavorati), n_steps=SETTIMANA,
                       step_seconds=900, repeat_shifts=True)


def test_meno_giorni_meno_lavoro():
    """La prova che conta: con cinque giorni su sette l'operatore fa meno interventi."""
    piano = {n: int(a[0]) for n, a in plan_arrays([BASELINE], step_seconds=900).items()}
    sette = simulate_reference(_mondo(None), piano, 0)["kpi"]
    cinque = simulate_reference(_mondo(LUN_VEN), piano, 0)["kpi"]
    assert cinque["jobs"] < sette["jobs"]
    assert cinque["swaps"] < sette["swaps"]
    assert cinque["requests"] == sette["requests"]      # la domanda non cambia: cambia chi la serve


@pytest.mark.parametrize("mode,device", [("early", "cpu"), ("masked", "cpu"),
                                         pytest.param("masked", "cuda", marks=CUDA),
                                         pytest.param("graph", "cuda", marks=CUDA)])
def test_i_due_motori_restano_identici(mode, device):
    world = _mondo(LUN_VEN)
    arrays = plan_arrays([BASELINE], step_seconds=900)
    scenari = torch.tensor([0, 2, 7])
    out = simulate_batched(world, arrays, scenari, device=device, mode=mode)
    for j, m in enumerate(scenari):
        rif = simulate_reference(world, {n: int(a[0]) for n, a in arrays.items()}, int(m))["kpi"]
        for n in KPI_NAMES:
            assert int(out["kpi"][n][0, j]) == rif[n], (n, j, m)
