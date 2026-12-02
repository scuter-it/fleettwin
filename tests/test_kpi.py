from types import SimpleNamespace

import pytest
import torch

from fleettwin.kpi import Economics, derived, format_table, summarise
from fleettwin.sim_reference import KPI_NAMES

# Two simulated days at 5-minute steps with 10 shift hours in total.
WORLD = SimpleNamespace(n_steps=576, step_seconds=300, shift_hours=10.0)


def kpi(**values):
    out = {n: torch.zeros((1, 2), dtype=torch.int64) for n in KPI_NAMES}
    for n, v in values.items():
        out[n] = torch.tensor([v], dtype=torch.int64)
    return out


def test_turnover_is_rides_per_in_service_vehicle_day():
    # 100 vehicles in service all the time for 2 days = 200 vehicle-days.
    k = kpi(served=[60, 30], in_service_steps=[100 * 576, 50 * 576])
    d = derived(k, WORLD)
    assert d["turnover"][0].tolist() == pytest.approx([0.3, 0.3])
    assert "margin_month" not in d


def test_margin_is_revenue_minus_logistics_per_month():
    k = kpi(served=[60, 0], op_m=[20_000, 0], in_service_steps=[1, 1])
    econ = Economics(revenue_per_ride=2.0, cost_per_shift_hour=5.0, cost_per_van_km=0.5)
    d = derived(k, WORLD, econ)
    month = 30 / 2  # two simulated days -> 30-day month
    assert d["revenue_month"][0, 0] == pytest.approx(60 * 2.0 * month)
    assert d["logistics_month"][0, 0] == pytest.approx((10 * 5.0 + 20 * 0.5) * month)
    assert d["margin_month"][0, 1] == pytest.approx(-(10 * 5.0) * month)


def test_money_columns_only_with_economics():
    k = kpi(served=[1, 2], in_service_steps=[576, 576], requests=[2, 2])
    assert "Margin" not in format_table(summarise(k, WORLD, ["p"]))
    assert "Margin" in format_table(summarise(k, WORLD, ["p"], Economics(1.0)))
