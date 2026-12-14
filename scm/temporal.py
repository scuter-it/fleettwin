"""Validate transferable time-dependent mobility and export a 5-minute World."""

import argparse
from collections import Counter
from datetime import timedelta
from pathlib import Path

import h3
import numpy as np
from scipy.special import ndtri
import yaml

from scm.mapper.city import CityLayout, pair_distances
from scm.mobility import cell_coverage, json_report, load_inputs, read_parquet
from scm.models.baseline import DemandModel, DestinationModel, TripModel, calendar
from scm.models.flows import BAND_LABELS, BANDS, STEP_SECONDS, TemporalFlowModel, band_index
from scm.profiler.osm import FUNCTIONS


def fit(trips, profiles, cells, days, weather, fleet):
    base = DemandModel.fit(trips, profiles, cells, days, weather, fleet)
    od = DestinationModel.fit(trips, profiles, cells)
    return TemporalFlowModel.fit(trips, profiles, cells, days, base, od)


def functional_mix(profiles, cells):
    densities = np.array([[profiles[cell][name] for name in FUNCTIONS] for cell in cells])
    totals = densities.sum(axis=1, keepdims=True)
    return np.divide(densities, totals, out=np.zeros_like(densities), where=totals > 0)


def flow_contrasts(joint, mix):
    # Apportion each trip across the function mixes at both endpoints.
    result = mix.T @ joint @ mix
    return {
        "housing_to_offices": float(result[0, 1]),
        "offices_to_housing": float(result[1, 0]),
        "housing_to_transit": float(result[0, 3]),
        "transit_to_housing": float(result[3, 0]),
    }


def score(trips, profiles, cells, model, origin_pool=None):
    if not trips:
        raise ValueError("The temporal or geographical holdout contains no rentals")
    index = {cell: i for i, cell in enumerate(cells)}
    origin = np.array([index[row["origin_h3"]] for row in trips])
    end = np.array([index[row["destination_h3"]] for row in trips])
    bands = np.array([band_index(row["started_at_utc"]) for row in trips])
    origin_static = model.demand.spatial_weights(profiles, cells)
    origin_timed = model.origin_weights(profiles, cells)
    if origin_pool is not None:
        selected = [index[cell] for cell in origin_pool]
        origin_static /= origin_static[selected].sum()
        origin_timed /= origin_timed[:, selected].sum(axis=1, keepdims=True)
    od_pooled, od_timed = model.destination_weights(profiles, cells)
    od_previous = model.destination.probabilities(profiles, cells)
    scores = {
        "rides": len(trips),
        "origin_log_loss": {
            "static": float(-np.log(origin_static[origin]).mean()),
            "timed": float(-np.log(origin_timed[bands, origin]).mean()),
        },
        "destination_log_loss": {
            "static_existing": float(-np.log(od_previous[origin, end]).mean()),
            "static_interactions": float(-np.log(od_pooled[origin, end]).mean()),
            "timed": float(-np.log(od_timed[bands, origin, end]).mean()),
        },
    }
    if origin_pool is None:
        mix = functional_mix(profiles, cells)
        scores["functional_flows"] = []
        for band in range(BANDS):
            mask = bands == band
            if not mask.any():
                continue
            observed = np.zeros_like(od_pooled)
            np.add.at(observed, (origin[mask], end[mask]), 1 / mask.sum())
            scores["functional_flows"].append({
                "band": band, "rides": int(mask.sum()),
                "observed": flow_contrasts(observed, mix),
                "static": flow_contrasts(origin_static[:, None] * od_pooled, mix),
                "timed": flow_contrasts(origin_timed[band, :, None] * od_timed[band], mix),
            })
    return scores


def score_volume(trips, test, days, test_days, model, weather, fleet):
    history = Counter(row["service_date"] for row in trips)
    observed = Counter(row["service_date"] for row in test)
    day_series = [history[day] for day in days]
    y = np.array([observed[day] for day in test_days])
    context = np.array([model.daily_volume(day, weather, fleet) for day in test_days])
    recent = []
    for actual in y:
        recent.append(float(np.mean(day_series[-28:])))
        day_series.append(actual)
    metrics = {}
    for label, values in (
        ("observed", y), ("training_mean", np.full(len(y), model.daily_mean)),
        ("same_day_context", context), ("trailing_28_days", np.array(recent)),
    ):
        metrics[label] = {
            "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "mae": float(np.abs(values - y).mean()),
        }
    return metrics


def validate(rides, profiles, start, stop, weather, fleet, holdout_days):
    first_train = start + timedelta(days=45)
    first_test = stop - timedelta(days=holdout_days)
    if holdout_days < 2 or first_test <= first_train:
        raise ValueError("Not enough days for footprint, training and holdout")
    cells = sorted({row[key] for row in rides if row["service_date"] < first_train
                    for key in ("origin_h3", "destination_h3")})
    if not cells or any(h3.get_resolution(cell) != 8 for cell in cells):
        raise ValueError("The temporal pilot requires a footprint of H3 resolution 8")
    train_source = [row for row in rides if first_train <= row["service_date"] < first_test]
    test_source = [row for row in rides if first_test <= row["service_date"] < stop]
    train = cell_coverage(train_source, set(cells))
    test = cell_coverage(test_source, set(cells))
    days = calendar(first_train, first_test)
    test_days = calendar(first_test, stop)
    model = fit(train, profiles, cells, days, weather, fleet)

    parent = {cell: h3.cell_to_parent(cell, 6) for cell in cells}
    blocks = Counter(parent.values())
    if len(blocks) < 2:
        raise ValueError("Need at least two geographical blocks")
    excluded = min(blocks, key=lambda block: (abs(blocks[block] / len(cells) - 0.2), block))
    held = [cell for cell in cells if parent[cell] == excluded]
    known = [cell for cell in cells if parent[cell] != excluded]
    geo_train = cell_coverage(train, set(known))
    geo_test = [row for row in test if parent[row["origin_h3"]] == excluded]
    geo_model = fit(geo_train, profiles, known, days, weather, fleet)
    report = {
        "h3_resolution": 8, "band_labels": BAND_LABELS,
        "footprint_cells": len(cells), "geo_held_cells": len(held),
        "first_training_day": str(first_train), "first_test_day": str(first_test),
        "last_test_day": str(stop - timedelta(days=1)), "train_rides": len(train),
        "test_rides_outside_footprint": len(test_source) - len(test),
        "temporal": score(test, profiles, cells, model),
        "geographical": score(geo_test, profiles, cells, geo_model, origin_pool=held),
        "daily_volume": score_volume(train, test, days, test_days, model.demand, weather, fleet),
    }
    return report, model, TripModel.fit(train, cells)


def world_tables(city, model, trip, daily_intents):
    cells = list(city)
    if not np.isfinite(daily_intents) or daily_intents <= 0:
        raise ValueError("Positive daily intensity required")
    if any(h3.get_resolution(cell) != 8 for cell in cells):
        raise ValueError("FleetTwin pilot requires synthetic H3 resolution 8")
    lam, bands = model.canonical_week(city, cells, daily_intents)
    _, od = model.destination_weights(city, cells)
    direct = pair_distances(cells)
    median = np.exp(trip.parameters(direct)).reshape(len(cells), len(cells), 2)
    distance = np.maximum(np.maximum(median[:, :, 0], direct * 1000), 1)
    quantiles = ndtri((np.arange(9) + 0.5) / 9)
    duration = np.maximum(median[None, :, :, 1] *
                          np.exp(quantiles[:, None, None] * trip.residual_std[1]),
                          distance[None, :, :] / (45_000 / 3600))
    timed = {
        "schema_version": 2, "step_seconds": STEP_SECONDS, "cells": np.array(cells),
        "lam_base": lam, "od_band_by_slot": bands, "od": od,
        "trip_distance_m": distance, "trip_duration_s": np.maximum(duration, 1),
    }
    return timed


def static_control(timed):
    lam = timed["lam_base"]
    daily_shares = lam.sum(axis=1) / lam.sum(axis=(1, 2))[:, None]
    fixed_lam = lam.sum(axis=2, keepdims=True) * daily_shares[:, None, :]
    weights = np.zeros((len(timed["od"]), lam.shape[2]))
    for day, occurrences in enumerate((5, 2)):
        np.add.at(weights, timed["od_band_by_slot"][day], occurrences * lam[day])
    pooled_od = np.einsum("bo,bod->od", weights, timed["od"]) / weights.sum(axis=0)[:, None]
    return {**timed, "lam_base": fixed_lam, "od_band_by_slot": np.zeros(lam.shape[:2], dtype=int),
            "od": pooled_od[None, :, :]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--profiles", required=True, type=Path, help="urban_profiles.parquet produced by scm.mobility")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--holdout-days", type=int, default=86)
    parser.add_argument("--static-control", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    rides, start, stop, weather, fleet = load_inputs(args.snapshot)
    profiles = {row["cell_id"]: row for row in read_parquet(args.profiles)}
    report, model, trip = validate(rides, profiles, start, stop, weather, fleet, args.holdout_days)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    city = CityLayout(**config["city"]).build_city(config["seed"])
    if set(city) & set(profiles):
        raise ValueError("Synthetic city overlaps the real footprint")
    world = world_tables(city, model, trip, config["scenario"]["daily_intents"])
    args.output.mkdir(mode=0o700, parents=True)
    np.savez_compressed(args.output / "fleet_twin_world_5min.npz", **world)
    if args.static_control:
        np.savez_compressed(args.output / "static_control.npz", **static_control(world))
    report["synthetic"] = {
        "cells": len(city), "daily_intents": list(world["lam_base"].sum(axis=(1, 2))),
        "step_seconds": STEP_SECONDS, "bands": len(world["od"]),
        "duration_quantiles": len(world["trip_duration_s"]), "approved_for_external_release": False,
    }
    json_report(args.output / "validation.json", report)


if __name__ == "__main__":
    main()
