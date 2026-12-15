"""Profile an internal snapshot, evaluate baselines and build a synthetic pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from hashlib import file_digest
import json
from pathlib import Path

import h3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from scm.contracts import DataOrigin
from scm.generator.events import FleetScenario, generate
from scm.mapper.city import CityLayout, pair_distances
from scm.models.baseline import (
    CIVIL_TZ, DemandModel, DestinationModel, EnergyModel, TripModel, calendar, quarter_index,
)
from scm.profiler.osm import OpenStreetMapProfiler, profile_rows


def read_parquet(path, columns=None):
    return pq.read_table(path, columns=columns).to_pylist()


def write_parquet(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)


def json_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_inputs(snapshot):
    manifest = json.loads((snapshot / "quality.json").read_text(encoding="utf-8"))
    rides = read_parquet(snapshot / "rides.parquet", [
        "origin_h3", "destination_h3", "service_date", "started_at_utc", "distance_m", "duration_s",
    ])
    # The extractor window is UTC. Drop its first partial local day and any next-day rides.
    start = date.fromisoformat(manifest["start_inclusive"]) + timedelta(days=1)
    stop = date.fromisoformat(manifest["end_exclusive"])
    weather = {row["weather_date"]: row for row in read_parquet(snapshot / "weather.parquet")}
    fleet = {row["service_date"]: row for row in read_parquet(snapshot / "fleet.parquet")}
    return [row for row in rides if start <= row["service_date"] < stop], start, stop, weather, fleet


def cell_coverage(trips, cells):
    return [r for r in trips if r["origin_h3"] in cells and r["destination_h3"] in cells]


def score(test, profiles, cells, days, weather, fleet, demand, destination, gravity, trip):
    index = {cell: i for i, cell in enumerate(cells)}
    origins = np.array([index[row["origin_h3"]] for row in test])
    dests = np.array([index[row["destination_h3"]] for row in test])
    observed = Counter(row["service_date"] for row in test)
    travel = np.array([[row["distance_m"], row["duration_s"]] for row in test], dtype=float)
    valid = np.isfinite(travel).all(axis=1) & (travel > 0).all(axis=1)
    direct = pair_distances(cells)[origins, dests]
    estimates = np.exp(trip.parameters(direct))
    output = {
        "rides": len(test),
        "origin_log_loss": {
            model: float(-np.log(demand.spatial_weights(profiles, cells, model)[origins]).mean())
            for model in ("uniform", "poisson", "neural")
        },
        "destination_log_loss": {
            name: float(-np.log(model.probabilities(profiles, cells)[origins, dests]).mean())
            for name, model in (("gravity", gravity), ("urban_features", destination))
        },
        "trip_mae_distance_m_duration_s": {
            "global_median": np.abs(travel[valid] - trip.global_median).mean(axis=0).tolist(),
            "distance_conditioned": np.abs(travel[valid] - estimates[valid]).mean(axis=0).tolist(),
        },
    }
    if days:
        actual = np.array([observed[day] for day in days])
        predicted = np.array([demand.daily_volume(day, weather, fleet) for day in days])
        output["days"] = len(days)
        output["daily_mae_rides"] = {
            "training_mean": float(np.abs(actual - demand.daily_mean).mean()),
            "day_weather_fleet": float(np.abs(actual - predicted).mean()),
        }
    return output


def _fit(trips, profiles, cells, days, weather, fleet, neural=False):
    return (
        DemandModel.fit(trips, profiles, cells, days, weather, fleet, neural=neural),
        DestinationModel.fit(trips, profiles, cells),
        TripModel.fit(trips, cells),
    )


def evaluate(rides, profiles, start, stop, weather, fleet, holdout_days):
    footprint_stop = start + timedelta(days=45)
    cut = stop - timedelta(days=holdout_days)
    if holdout_days < 1 or cut <= footprint_stop:
        raise ValueError("Not enough coverage for the footprint, training and holdout windows")
    cells = sorted({r[key] for r in rides if r["service_date"] < footprint_stop
                    for key in ("origin_h3", "destination_h3")})
    footprint = set(cells)
    all_train = [r for r in rides if footprint_stop <= r["service_date"] < cut]
    all_test = [r for r in rides if cut <= r["service_date"] < stop]
    train, test = cell_coverage(all_train, footprint), cell_coverage(all_test, footprint)
    if not test:
        raise ValueError("No held-out temporal rides in the fixed footprint")
    train_days = calendar(footprint_stop, cut)
    test_days = calendar(cut, stop)
    demand, od, trip = _fit(train, profiles, cells, train_days, weather, fleet, neural=True)
    gravity = DestinationModel.fit(train, profiles, cells, gravity=True)
    temporal = score(test, profiles, cells, test_days, weather, fleet, demand, od, gravity, trip)
    temporal["rides_outside_footprint"] = len(all_test) - len(test)

    groups = Counter(h3.cell_to_parent(cell, h3.get_resolution(cell) - 2) for cell in cells)
    if len(groups) < 2:
        raise ValueError("Geographical validation needs at least two H3 parent groups")
    region = min(groups, key=lambda group: (abs(groups[group] / len(cells) - 0.20), group))
    held = {c for c in cells if h3.cell_to_parent(c, h3.get_resolution(c) - 2) == region}
    known = sorted(footprint - held)
    geo_train = cell_coverage(train, set(known))
    geo_test = [r for r in test if r["origin_h3"] in held]
    if not geo_test:
        raise ValueError("No held-out rentals originate in the geographical block")
    geo_demand, geo_od, geo_trip = _fit(
        geo_train, profiles, known, train_days, weather, fleet, neural=True
    )
    geo_gravity = DestinationModel.fit(geo_train, profiles, known, gravity=True)
    geographic = score(
        geo_test, profiles, cells, [], weather, fleet, geo_demand, geo_od, geo_gravity, geo_trip
    )
    origin_index = {cell: i for i, cell in enumerate(sorted(held))}
    origins = [origin_index[row["origin_h3"]] for row in geo_test]
    geographic["origin_log_loss"] = {
        method: float(-np.log(geo_demand.spatial_weights(profiles, sorted(held), method)[origins]).mean())
        for method in ("uniform", "poisson", "neural")
    }
    geographic["heldout_cells"] = len(held)
    report = {
        "footprint_cells": len(cells),
        "footprint_calibration_stop_exclusive": footprint_stop.isoformat(),
        "training_stop_exclusive": cut.isoformat(),
        "training_rides": len(train),
        "training_rides_outside_footprint": len(all_train) - len(train),
        "temporal": temporal,
        "spatial_temporal": geographic,
    }
    return report, (demand, od, trip)


def quarter_starts(day):
    start = int(datetime.combine(day, time.min, CIVIL_TZ).timestamp())
    stop = int(datetime.combine(day + timedelta(days=1), time.min, CIVIL_TZ).timestamp())
    return [datetime.fromtimestamp(value, UTC) for value in range(start, stop, 900)]


def build_pilot(config, source_cells, models, output):
    rng_seed = config["seed"]
    city = CityLayout(**config["city"]).build_city(rng_seed)
    cells = list(city)
    if set(cells) & set(source_cells):
        raise ValueError("The synthetic layout intersects the real footprint")
    settings = config["scenario"]
    first = settings["start"]
    days = calendar(first, first + timedelta(days=settings["days"]))
    if not days or settings["daily_intents"] <= 0:
        raise ValueError("Pilot needs positive duration and scenario intensity")
    scenario = FleetScenario(**config["fleet"])
    energy = EnergyModel(settings["energy_wh_per_km"])
    if energy.wh_per_km <= 0:
        raise ValueError("Scenario energy coefficient must be positive")
    demand, destination, trip = models
    shares = demand.spatial_weights(city, cells)
    od = destination.probabilities(city, cells)
    # The scenario intensity is fixed. The learned daily model remains a validation
    # baseline whose synthetic volume inputs still need calibration.
    starts = []
    rates = []
    for day in days:
        slots = quarter_starts(day)
        counts = Counter(map(quarter_index, slots))
        weights = demand.quarter_weights(day)
        starts.extend(slots)
        rates.extend(weights[quarter_index(t)] / counts[quarter_index(t)] for t in slots)
    lam = np.outer(rates, shares) * settings["daily_intents"]
    events = generate(starts, lam, cells, od, trip, energy, scenario, rng_seed)
    events.sort(key=lambda row: row["timestamp_utc"])
    output.mkdir(parents=True, mode=0o700)
    write_parquet(output / "events.parquet", events)
    write_parquet(output / "city.parquet", [
        {"cell_id": cell, **values, "data_origin": DataOrigin.RULE_BASED.value}
        for cell, values in city.items()
    ])
    direct = pair_distances(cells)
    trip_m = np.maximum(np.exp(trip.parameters(direct)[..., 0]).reshape(direct.shape), direct * 1000)
    weekday = demand.quarter_rates[int(first.weekday() >= 5)]
    normalized_day = weekday / weekday.sum() * settings["daily_intents"]
    np.savez_compressed(output / "fleet_twin_world.npz", schema_version=1, cells=np.array(cells),
                        lam_base=np.outer(normalized_day, shares), od=od, trip_distance_m=trip_m)
    report = {
        "schema_version": 1, "seed": rng_seed, "cells": len(cells), "days": len(days),
        "event_counts": dict(Counter(row["event_type"] for row in events)),
        "energy_calibration": "assumed", "approved_for_external_release": False,
        "intent_semantics": "synthetic scenarios calibrated on observed rentals",
    }
    json_report(output / "manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--osm", required=True, type=Path)
    parser.add_argument("--osm-source", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--private-output", required=True, type=Path)
    parser.add_argument("--synthetic-output", required=True, type=Path)
    parser.add_argument("--holdout-days", type=int, default=60)
    args = parser.parse_args()
    if args.private_output.exists() or args.synthetic_output.exists():
        raise FileExistsError("Use new output directories")
    rides, start, stop, weather, fleet = load_inputs(args.snapshot)
    cells = sorted({ride[key] for ride in rides for key in ("origin_h3", "destination_h3")})
    profiles = OpenStreetMapProfiler(args.osm).profile(cells)
    report, models = evaluate(rides, profiles, start, stop, weather, fleet, args.holdout_days)
    args.private_output.mkdir(parents=True, mode=0o700)
    write_parquet(args.private_output / "urban_profiles.parquet", profile_rows(profiles))
    with args.osm.open("rb") as source:
        report["osm_sha256"] = file_digest(source, "sha256").hexdigest()
    report["osm_source"] = args.osm_source
    report["profiled_cells"] = len(profiles)
    json_report(args.private_output / "validation.json", report)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    pilot = build_pilot(config, profiles, models, args.synthetic_output)
    print(json.dumps({"profiled_cells": len(profiles), "pilot": pilot}, indent=2))


if __name__ == "__main__":
    main()
