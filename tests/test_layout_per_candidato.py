"""Un layout proprio per ogni candidato: le posizioni di partenza diventano una riga per candidato
invece di una condivisa. Con lo stesso layout per tutti i numeri non devono cambiare di un bit; con
layout diversi i due motori devono restare d'accordo, riga per riga."""

from dataclasses import replace

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world import build_world, check_start_cells

FLEET = FleetConfig(n_vehicles=40, initial_incidents=1, initial_workshop_faults=2)
OPS = OpsConfig(shifts=((9.0, 4.0),), battery_capacity=6)
SCENARIOS = torch.tensor([0, 1, 2, 5, 11])
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
MODES_AND_DEVICES = [("early", "cpu"), ("masked", "cpu"),
                     pytest.param("masked", "cuda", marks=CUDA), pytest.param("graph", "cuda", marks=CUDA)]
PIANI = [BASELINE,
         replace(BASELINE, name="idle24_demand", relocate_idle_hours=24.0, relocation_target=1),
         replace(BASELINE, name="swap350", swap_opportunistic_permille=350)]


def _world():
    return build_world(CityConfig(radius_rings=4, daily_requests=400.0), FLEET, OPS)


def _layout(world, seme: int) -> torch.Tensor:
    """Un layout qualsiasi ma riproducibile: ogni veicolo in un esagono estratto a caso."""
    g = torch.Generator().manual_seed(seme)
    return torch.randint(0, world.n_cells, (world.n_vehicles,), generator=g)


def _batched(world, piani, start_cells=None, mode="early", device="cpu"):
    return simulate_batched(world, plan_arrays(piani), SCENARIOS, device=device,
                            mode=mode, start_cells=start_cells)["kpi"]


def test_senza_layout_non_cambia_nulla():
    """Il valore predefinito None è il comportamento di oggi, in tutti e due i motori."""
    world = _world()
    atteso = {n: v.clone() for n, v in _batched(world, PIANI).items()}
    uguale = world.init["cell"][None, :].repeat(len(PIANI), 1)
    ottenuto = _batched(world, PIANI, uguale)
    for n in KPI_NAMES:
        assert torch.equal(ottenuto[n], atteso[n]), n
    plan = {n: a[0] for n, a in plan_arrays([BASELINE]).items()}
    for m in SCENARIOS:
        assert (simulate_reference(world, plan, int(m), world.init["cell"])["kpi"]
                == simulate_reference(world, plan, int(m))["kpi"])


@pytest.mark.parametrize("mode,device", MODES_AND_DEVICES)
def test_ogni_candidato_parte_dal_suo_layout(mode, device):
    """Riga per riga, il motore a lotti dà gli stessi numeri del motore di riferimento con quel layout."""
    world = _world()
    layout = torch.stack([_layout(world, 100 + k) for k in range(len(PIANI))])
    kpi = _batched(world, PIANI, layout, mode=mode, device=device)
    for k, piano in enumerate(PIANI):
        plan = {n: a[k] for n, a in plan_arrays(PIANI).items()}
        for j, m in enumerate(SCENARIOS):
            atteso = simulate_reference(world, plan, int(m), layout[k])["kpi"]
            for n in KPI_NAMES:
                assert int(kpi[n][k, j]) == atteso[n], (n, k, int(m))


def test_un_layout_diverso_cambia_i_risultati():
    """Se spostare i veicoli non cambiasse niente, il test sopra non direbbe nulla."""
    world = _world()
    oggi = _batched(world, PIANI)
    altro = _batched(world, PIANI, torch.stack([_layout(world, 7)] * len(PIANI)))
    assert not torch.equal(altro["served"], oggi["served"])


def test_lo_stesso_piano_con_due_layout_diversi():
    """Due candidati possono essere lo stesso piano su layout diversi: è così che lavora la Ricerca layout."""
    world = _world()
    piani = [BASELINE, BASELINE]
    layout = torch.stack([_layout(world, 1), _layout(world, 2)])
    kpi = _batched(world, piani, layout)
    assert not torch.equal(kpi["served"][0], kpi["served"][1])


def test_rifiuta_un_layout_sbagliato():
    world = _world()
    with pytest.raises(ValueError, match="shape"):
        _batched(world, PIANI, torch.zeros(len(PIANI) + 1, world.n_vehicles, dtype=torch.int64))
    with pytest.raises(ValueError, match="shape"):
        _batched(world, PIANI, torch.zeros(len(PIANI), world.n_vehicles + 3, dtype=torch.int64))
    with pytest.raises(ValueError, match="cell indices"):
        _batched(world, PIANI, torch.full((len(PIANI), world.n_vehicles), world.n_cells, dtype=torch.int64))
    with pytest.raises(ValueError, match="cell indices"):
        _batched(world, PIANI, torch.full((len(PIANI), world.n_vehicles), -1, dtype=torch.int64))


def test_il_controllo_accetta_una_riga_sola_e_le_liste():
    world = _world()
    uno = check_start_cells([0] * world.n_vehicles, 1, world.n_vehicles, world.n_cells)
    assert uno.shape == (1, world.n_vehicles) and uno.dtype == torch.int64
    assert check_start_cells(None, 3, world.n_vehicles, world.n_cells) is None
