"""Day generator for FleetTwin: format B, version 1 (fleettwin-run `docs/formati/B-giornate.md`).

    citta(modello_citta, mondo_ipotetico) -> dict             the City block, once per run
    giornata(modello_citta, mondo_ipotetico, data) -> dict    the Day block of one date (AAAA-MM-GG)

`modello_citta` is a City model folder holding `formulas.pkl` (`python -m scm.behavior export`, junction A)
and `world_model.npz` (`python -m scm.worldmodel`), or a `ModelloCitta` already loaded: load it once, then
call `giornata` once per day. `mondo_ipotetico` is the `mondo.scenario` block of a Scheda, i.e. a scenario
spec of `scm.behavior.scenario` (month, rain, precip_mm, temp_max_c, holiday, demand_scale, service_area,
bonus, esagoni_chiusi, observed_geography, day_factor_sd, day_factor_seed). `nome_file` is ignored.

A day's date sets its weekday, day of year, month and holiday. Weather: the spec's values when given, else the
observed weather of that date when it is in the fitted calendar, else no rain and the seasonal norm of the
date. Holiday: the spec's `holiday` when given, else the observed calendar, else the Italian public holidays
plus 7 December (Sant'Ambrogio, Milan). The spec's `month` only matters for the City block through its
weather (trip times); the demand of a day follows its own date.

The Day's `lam` has no noise unless the spec sets `day_factor_sd` (problem M4): then the whole day is scaled by
a lognormal factor with mean 1, fixed by (day_factor_seed, date). Everything else is deterministic.

Blocks hold torch tensors (float64 / int64 / bool), lists of str and plain str, with exactly the keys of format
B version 1. No FleetTwin import. `scrivi` saves a block as .npz with the same keys, which
`python -m ftrun.formato_b controlla` checks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dateutil.easter import easter

from scm.behavior.scenario import (Fitted, _start, build_scenario, calendar_days, closed_cells, day_factor,
                                   day_frame, hourly_demand, transfer_features)

# Format B version 2 (14/12): the City block carries `cattura_utenti` (q), so `lam` are users opening the
# app and a user in front of n free vehicles rents one with probability 1 - (1 - q)**n. Version 1 is that
# same format with q = 1, which is why fleettwin-run reads both. Without this the generator could not write
# a day for the City model we froze on 10/12 (v0.7, q = 0.45): it refused, correctly, rather than inflate
# the demand in silence.
FORMATO_B = 2
SLOTS = 288

# Format B City block: required keys, then the optional keys FleetTwin uses or ignores today.
CITY_REQUIRED = ("cells", "centre_cell", "in_centre", "depot", "workshop", "event_cells",
                 "van_distance_m", "van_travel_s", "od", "trip_distance_m", "trip_duration_s")
# `cattura_utenti` is not here: it does not come from the scenario dict, `citta()` writes it from the fit.
CITY_OPTIONAL = ("features", "feature_names", "source_json",
                 "cell_latlng", "event_names", "service_area", "damage_rate", "not_found_rate",
                 "volt_per_km", "bonus_pct", "bonus_kappa", "bonus_transform",
                 "od_alts", "od_utility_base", "latent_requests_hourly")
STRING_LISTS = ("cells", "feature_names", "event_names")
STRINGS = ("source_json", "bonus_transform")
DAY_ONLY = ("day_factor_sd", "day_factor_seed", "nome_file")

# Italian public holidays (month, day), plus Sant'Ambrogio (7 Dec) for Milan; Easter Monday is computed.
FIXED_HOLIDAYS = {(1, 1), (1, 6), (4, 25), (5, 1), (6, 2), (8, 15), (11, 1), (12, 7), (12, 8), (12, 25), (12, 26)}


@dataclass
class ModelloCitta:
    """A City model loaded once: the exported formulas and the world model they apply to."""

    fit: Fitted
    world_path: Path
    _scenarios: dict = field(default_factory=dict, repr=False)

    @staticmethod
    def load(path) -> "ModelloCitta":
        folder = Path(path).expanduser()
        return ModelloCitta(Fitted.load(folder / "formulas.pkl"), folder / "world_model.npz")

    def scenario(self, spec: dict) -> dict:
        """build_scenario for the spec's run-level levers, cached (the City block and the day settings)."""
        run_spec = {k: v for k, v in spec.items() if k not in DAY_ONLY}
        key = json.dumps(run_spec, sort_keys=True, default=str)
        if key not in self._scenarios:
            self._scenarios[key] = build_scenario(self.fit, self.world_path, run_spec)[0]
        return self._scenarios[key]


def _modello(modello_citta) -> ModelloCitta:
    return modello_citta if isinstance(modello_citta, ModelloCitta) else ModelloCitta.load(modello_citta)


def _tensor(value):
    a = np.asarray(value)
    if a.dtype == bool:
        return torch.from_numpy(a.copy())
    if np.issubdtype(a.dtype, np.integer):
        return torch.from_numpy(a.astype(np.int64))
    return torch.from_numpy(a.astype(np.float64))


def citta(modello_citta, mondo_ipotetico: dict | None = None) -> dict:
    """The City block for this City model and hypothetical world: one per run."""
    m = _modello(modello_citta)
    src = m.scenario(mondo_ipotetico or {})
    out = {"formato_b": torch.tensor(FORMATO_B)}
    if m.fit.capture_q is not None:
        # Version 2's one new key. It is written only when the model was fitted with it: a model without it
        # means "served whenever a vehicle is there", which is q = 1 and the reader's default.
        out["cattura_utenti"] = torch.tensor(float(m.fit.capture_q), dtype=torch.float64)
    for k in CITY_REQUIRED + CITY_OPTIONAL:
        if k not in src:
            continue
        v = src[k]
        if k in STRING_LISTS:
            out[k] = [str(x) for x in np.asarray(v).tolist()]
        elif k in STRINGS:
            out[k] = str(np.asarray(v))
        else:
            out[k] = _tensor(v)
    return out


def is_holiday(date: pd.Timestamp) -> bool:
    """Italian public holidays, Easter Monday and Sant'Ambrogio: for dates outside the observed calendar."""
    monday = pd.Timestamp(easter(date.year)) + pd.Timedelta(days=1)
    return (date.month, date.day) in FIXED_HOLIDAYS or date.normalize() == monday


def day_spec(fit: Fitted, spec: dict, data: str) -> dict:
    """The weather, holiday and strike of one date: the spec's values, else the observed calendar, else the
    defaults (no strike)."""
    date = pd.Timestamp(data)
    observed = calendar_days(fit, data, data)
    d = dict(observed[0]) if observed else {"date": date.strftime("%Y-%m-%d"), "holiday": is_holiday(date)}
    d["date"] = date.strftime("%Y-%m-%d")
    if spec.get("holiday") is not None:
        d["holiday"] = bool(spec["holiday"])
    if spec.get("rain") is not None or spec.get("precip_mm") is not None:
        d.pop("precip_mm", None)
        precip = spec.get("precip_mm")
        d["rain"] = bool(spec["rain"]) if spec.get("rain") is not None else float(precip) >= 1
        if precip is not None:
            d["precip_mm"] = float(precip)
    if spec.get("temp_max_c") is not None:
        d["temp_max_c"] = float(spec["temp_max_c"])
    for key in ("strike", "rail_strike"):
        if spec.get(key) is not None:
            d[key] = spec[key]
    return d


def giornata(modello_citta, mondo_ipotetico: dict | None, data: str) -> dict:
    """The Day block of `data` (AAAA-MM-GG): expected requests per 5-minute slot and cell, already with the
    date's calendar and weather and the spec's levers."""
    m = _modello(modello_citta)
    if m.fit.vehicle_exponent is not None:
        # Format B version 1 `lam` is users per cell; per-vehicle demand is another unit (it multiplies
        # n**vehicle_exponent) and would be read as users without an error. It needs a new format B version,
        # agreed with fleettwin-run. Export with --per-vehicle --users for format B.
        raise ValueError("format B v1 carries users per cell: this model is demand per vehicle "
                         "(export it with --per-vehicle --users)")
    if m.fit.capture_q is not None and not 0.0 < m.fit.capture_q <= 1.0:
        raise ValueError(f"capture_q must be above 0 and at most 1: this model has {m.fit.capture_q:g}")
    spec = mondo_ipotetico or {}
    src = m.scenario(spec)
    fit, t = m.fit, m.fit.tables
    same_city = not spec.get("world") and not spec.get("features")
    names = [str(n) for n in src["feature_names"]]
    z = t.z if same_city else transfer_features(t, src["features"], names)

    d = day_spec(fit, spec, data)
    frame = day_frame([d], fit.demand.seasonal_norm)
    hourly = hourly_demand(fit, t, frame, z, src["service_area"], spec)[0]                     # [24, C]
    sd = float(spec.get("day_factor_sd") or 0.0)
    if sd:
        hourly = hourly * day_factor(d["date"], sd, int(spec.get("day_factor_seed", 0)))
    row = frame.iloc[0]
    out = {
        "formato_b": torch.tensor(FORMATO_B), "data": d["date"],
        "lam": torch.from_numpy(np.repeat(hourly / 12.0, 12, axis=0).astype(np.float64)),
        "od_band_by_slot": torch.from_numpy(np.asarray(src["od_band_by_slot"])[int(row.day_type)].astype(np.int64)),
        "giorno_settimana": torch.tensor(int(row.dow)),
        "festivo": torch.tensor(bool(row.is_holiday)),
        "pioggia_mm": torch.tensor(float(row.precip_mm), dtype=torch.float64),
        "temp_max_c": torch.tensor(float(row.temp_max_c), dtype=torch.float64),
    }
    start = _start(fit, None, int(row.month)) if same_city else None
    if start is not None:
        start[closed_cells(spec, [str(c) for c in src["cells"]])] = 0.0
        out["initial_vehicles"] = torch.from_numpy(start.astype(np.float64))
    return out


def scrivi(percorso, blocco: dict) -> Path:
    """Save a City or Day block as .npz with the same keys (strings as NumPy unicode arrays)."""
    arrays = {}
    for k, v in blocco.items():
        if isinstance(v, torch.Tensor):
            arrays[k] = v.cpu().numpy()
        elif isinstance(v, (list, tuple)):
            arrays[k] = np.array([str(x) for x in v])
        else:
            arrays[k] = np.array(str(v))
    p = Path(percorso).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return p
