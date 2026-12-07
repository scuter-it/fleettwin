"""Un tetto agli spostamenti per turno (S3).

Nella realtà 46 veicoli al giorno sono fermi da più di sette giorni e l'operatore ne sposta 2,6, cioè il 6%:
la soglia del fermo è un filtro, non un grilletto. FleetTwin la tratta da grilletto e riempie di spostamenti
tutta la capacità libera, così i cambi batteria restano indietro. `max_relocations_per_shift` mette il tetto;
il valore predefinito non mette nessun tetto, cioè è il comportamento di oggi."""

from dataclasses import replace

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig, Policy
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world import build_world

FLEET = FleetConfig(n_vehicles=40, initial_incidents=1, initial_workshop_faults=2)
OPS = OpsConfig(shifts=((9.0, 8.0),), battery_capacity=6)          # un turno solo al giorno
SCENARIOS = torch.tensor([0, 1, 2, 5, 11])
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
MODES_AND_DEVICES = [("early", "cpu"), ("masked", "cpu"),
                     pytest.param("masked", "cuda", marks=CUDA), pytest.param("graph", "cuda", marks=CUDA)]
# idle basso e soglia di coppia larga: molti candidati allo spostamento, così il tetto morde
MOBILE = replace(BASELINE, name="mobile", relocate_idle_hours=6.0)


def _world():
    return build_world(CityConfig(radius_rings=4, daily_requests=400.0), FLEET, OPS)


def _con_tetto(n):
    return replace(MOBILE, name=f"tetto{n}", max_relocations_per_shift=n)


def _batched(world, piani, mode="early", device="cpu"):
    return simulate_batched(world, plan_arrays(piani), SCENARIOS, device=device, mode=mode)["kpi"]


def test_il_valore_predefinito_non_cambia_nulla():
    """Nessun tetto = il comportamento di oggi, in tutti e due i motori."""
    world = _world()
    oggi = _batched(world, [BASELINE, MOBILE])
    enorme = _batched(world, [_con_tetto(10**9), replace(MOBILE, max_relocations_per_shift=10**9)])
    for n in KPI_NAMES:
        assert torch.equal(enorme[n][1], oggi[n][1]), n
    plan = {n: a[0] for n, a in plan_arrays([MOBILE]).items()}
    senza = {n: a[0] for n, a in plan_arrays([_con_tetto(10**9)]).items()}
    for m in SCENARIOS:
        assert simulate_reference(world, senza, int(m))["kpi"] == simulate_reference(world, plan, int(m))["kpi"]


def test_il_tetto_e_rispettato():
    """Con un turno solo al giorno, i veicoli spostati non superano mai il tetto."""
    world = _world()
    for n in (0, 1, 2, 3, 5):
        kpi = _batched(world, [_con_tetto(n)])
        assert int(kpi["relocated"].max()) <= n, n


def test_il_tetto_morde_davvero():
    """Senza tetto se ne fanno di più: altrimenti il test sopra non direbbe nulla."""
    world = _world()
    kpi = _batched(world, [MOBILE, _con_tetto(2), _con_tetto(0)])
    assert int(kpi["relocated"][0].min()) > 2
    assert int(kpi["relocated"][2].max()) == 0


def test_la_capacita_liberata_torna_agli_altri_lavori():
    """È il punto di S3: togliendo spostamenti l'operatore non resta fermo."""
    world = _world()
    kpi = _batched(world, [MOBILE, _con_tetto(1)])
    senza, con = kpi["swaps"][0].sum(), kpi["swaps"][1].sum()
    assert con >= senza, (int(senza), int(con))


@pytest.mark.parametrize("mode,device", MODES_AND_DEVICES)
def test_i_due_motori_restano_identici(mode, device):
    piani = [MOBILE, _con_tetto(3), _con_tetto(1), _con_tetto(0)]
    world = _world()
    kpi = _batched(world, piani, mode=mode, device=device)
    for k in range(len(piani)):
        plan = {n: a[k] for n, a in plan_arrays(piani).items()}
        for j, m in enumerate(SCENARIOS):
            atteso = simulate_reference(world, plan, int(m))["kpi"]
            for n in KPI_NAMES:
                assert int(kpi[n][k, j]) == atteso[n], (n, k, int(m))


def test_un_tetto_negativo_e_un_errore():
    with pytest.raises(ValueError, match="max_relocations_per_shift"):
        Policy(name="no", max_relocations_per_shift=-1)
