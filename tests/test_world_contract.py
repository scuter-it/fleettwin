"""The World contract: one statement of what every builder must hand to the engines.

Four code paths build a World and they are not duplicates — they read different inputs:
the synthetic one in `world.py`, schema 3 and 4 files in `world_model.py`, schema 1 and 2
learned tables in `scm/adapters/world.py`, and format B in `ftrun/formato_b.py`. What they
share is the object the engines consume, and until now nothing said what it had to look
like. These tests check that the statement is real: that it passes on every path, and that
it fails on breakage the engines would otherwise swallow.
"""

import dataclasses

import numpy as np
import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.world import build_world, check_world


@pytest.fixture(scope="module")
def world():
    return build_world(CityConfig(centre_lat=43.60, centre_lng=3.88, radius_rings=1),
                       FleetConfig(n_vehicles=20), OpsConfig(), n_steps=96, scenario_seed=5)


def rotto(world, **campi):
    return dataclasses.replace(world, **campi)


def test_a_real_world_satisfies_the_contract(world):
    check_world(world)


def test_the_adapter_paths_satisfy_it(tmp_path, world):
    from scm.adapters.world import build_world as adapted

    city, fleet, ops = CityConfig(centre_lat=43.60, centre_lng=3.88, radius_rings=1), FleetConfig(n_vehicles=20), OpsConfig()
    check_world(adapted(city, fleet, ops, 96, 5))
    cells = sorted(world.cells)
    n = len(cells)
    tables = tmp_path / "s1.npz"
    np.savez(tables, schema_version=1, cells=np.array(cells), lam_base=np.full((96, n), 0.1),
             od=np.full((n, n), 1 / n), trip_distance_m=np.full((n, n), 1450))
    check_world(adapted(city, fleet, ops, 96, 5, learned_path=tables))


def test_it_catches_a_cell_count_that_does_not_match(world):
    with pytest.raises(ValueError, match="n_cells"):
        check_world(rotto(world, n_cells=world.n_cells + 1))


def test_it_catches_a_wrong_shape(world):
    with pytest.raises(ValueError, match="ring has shape"):
        check_world(rotto(world, ring=torch.zeros(world.n_cells + 3, dtype=torch.int64)))
    with pytest.raises(ValueError, match="dist_m has shape"):
        check_world(rotto(world, dist_m=torch.zeros(7)))
    with pytest.raises(ValueError, match="forecast_milli"):
        check_world(rotto(world, forecast_milli=torch.zeros(3, 3)))


def test_it_catches_a_cell_index_outside_the_grid(world):
    with pytest.raises(ValueError, match="depot is cell"):
        check_world(rotto(world, depot=world.n_cells))


def test_it_catches_the_capture_pair_being_inconsistent(world):
    """The dangerous one: a share below 1 with no thresholds means every user is served
    while the run believes it serves a share of them. Silent, and it changes the result."""
    with pytest.raises(ValueError, match="every user would be served"):
        check_world(rotto(world, capture_q=0.45, capture_thr=None))
    with pytest.raises(ValueError, match="thresholds would be ignored"):
        check_world(rotto(world, capture_q=1.0, capture_thr=torch.zeros(4)))


def test_it_catches_feature_names_that_do_not_match_the_columns(world):
    with pytest.raises(ValueError, match="feature names"):
        check_world(rotto(world, cell_features=torch.zeros(world.n_cells, 4),
                          feature_names=("a", "b")))


def test_it_catches_an_initial_fleet_with_ragged_arrays(world):
    init = dict(world.init)
    init["soc"] = init["soc"][:-1]
    with pytest.raises(ValueError, match="different lengths"):
        check_world(rotto(world, init=init))


def test_it_reports_every_problem_at_once(world):
    """One run, the whole list: fixing them one error message at a time is slow."""
    with pytest.raises(ValueError) as e:
        check_world(rotto(world, n_cells=world.n_cells + 1, depot=99999))
    assert str(e.value).count("  - ") >= 2


def test_optional_fields_may_be_absent(world):
    check_world(rotto(world, neighbours=None, is_bonus=None, cell_features=None,
                      od_band_by_step=None, event_cells=None))
