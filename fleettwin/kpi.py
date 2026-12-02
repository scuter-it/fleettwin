"""Reduction of per-(plan, scenario) KPIs to per-plan statistics.

v0.1 runs this step on the host (CPU tensors). Moving the reductions over
the scenario axis (means, quantiles) to the device is part of the
hackathon work.

Two business objectives sit next to the operational metrics:

* turnover: rides per in-service vehicle per day. A vehicle is in service
  in a step when it can be rented or is on a ride.
* margin: ride revenue minus logistics cost, scaled to a 30-day month. It
  needs the economic values of the operator (Economics); without them the
  money columns are left out, never filled with made-up defaults.
"""

from dataclasses import dataclass

import torch

DAYS_PER_MONTH = 30


@dataclass(frozen=True)
class Economics:
    """Money values in euro, supplied by the operator."""
    revenue_per_ride: float
    cost_per_shift_hour: float = 0.0  # operator, mechanic and van as one general cost
    cost_per_van_km: float = 0.0


OPERATIONAL = (
    ("moved_per_shift_h", "Vehicles moved / shift h"),
    ("interventions_per_shift_h", "Interventions / shift h"),
    ("service_rate", "Requests served (share)"),
    ("lost", "Requests lost"),
    ("op_km", "Operator km"),
    ("low_battery_vh", "Low-battery vehicle-hours"),
    ("turnover", "Rides / vehicle / day"),
)
MONEY = (
    ("revenue_month", "Revenue / month (EUR)"),
    ("logistics_month", "Logistics cost / month (EUR)"),
    ("margin_month", "Margin / month (EUR)"),
)
METRICS = OPERATIONAL  # kept for callers of v0.1

# Objectives a plan can be ranked by (higher is better for all of them).
OBJECTIVES = {
    "moved": "moved_per_shift_h",
    "service": "service_rate",
    "turnover": "turnover",
    "margin": "margin_month",
}


def metrics(econ: Economics | None = None) -> tuple:
    return OPERATIONAL + (MONEY if econ is not None else ())


def derived(kpi: dict, world, econ: Economics | None = None) -> dict:
    """Per-(plan, scenario) metrics, float64 tensors of shape [K, M]."""
    kpi = {n: v.double() for n, v in kpi.items()}
    sh = max(world.shift_hours, 1e-9)
    days = world.n_steps * world.step_seconds / 86400.0
    moved = kpi["relocated"] + kpi["recovered"]
    interventions = moved + kpi["swaps"] + kpi["repairs"]
    vehicle_days = kpi["in_service_steps"] * world.step_seconds / 86400.0
    d = {
        "moved_per_shift_h": moved / sh,
        "interventions_per_shift_h": interventions / sh,
        "service_rate": kpi["served"] / torch.clamp(kpi["requests"], min=1),
        "lost": kpi["lost"],
        "op_km": kpi["op_m"] / 1000.0,
        "low_battery_vh": kpi["low_battery_steps"] * world.step_seconds / 3600.0,
        "turnover": kpi["served"] / torch.clamp(vehicle_days, min=1e-9),
    }
    if econ is not None:
        month = DAYS_PER_MONTH / days
        revenue = kpi["served"] * econ.revenue_per_ride * month
        logistics = (world.shift_hours * econ.cost_per_shift_hour
                     + d["op_km"] * econ.cost_per_van_km) * month
        d["revenue_month"] = revenue
        d["logistics_month"] = logistics
        d["margin_month"] = revenue - logistics
    return d


def summarise(kpi: dict, world, names: list, econ: Economics | None = None) -> list:
    """Mean, 10th and 90th percentile over scenarios, one row per plan."""
    d = derived(kpi, world, econ)
    rows = []
    for i, name in enumerate(names):
        row = {"plan": name}
        for key, _ in metrics(econ):
            x = d[key][i]
            row[key] = (float(x.mean()), float(torch.quantile(x, 0.1)), float(torch.quantile(x, 0.9)))
        rows.append(row)
    return rows


def format_table(rows: list) -> str:
    keys = [(k, label) for k, label in OPERATIONAL + MONEY if rows and k in rows[0]]
    head = ["plan"] + [label for _, label in keys]
    lines = [" | ".join(head), " | ".join("---" for _ in head)]
    for r in rows:
        cells = [r["plan"]]
        for key, _ in keys:
            mean, lo, hi = r[key]
            fmt = {"service_rate": "{:.3f}", "turnover": "{:.2f}"}.get(
                key, "{:.0f}" if key.endswith("_month") else "{:.1f}")
            cells.append(f"{fmt.format(mean)} [{fmt.format(lo)}-{fmt.format(hi)}]")
        lines.append(" | ".join(cells))
    return "\n".join(lines)
