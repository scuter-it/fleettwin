"""Compare 5 vs 15 minutes and time-dependent vs fixed flows in FleetTwin."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import simulate_reference
from scm.adapters.world import build_world
from scm.mobility import json_report


def to_numpy(value):
    """FleetTwin is PyTorch-only: bring its tensors (nested in dicts) back to NumPy for the report."""
    if isinstance(value, dict):
        return {key: to_numpy(item) for key, item in value.items()}
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


def check_reference(world, plans, seeds, batched):
    for plan_index in range(len(plans["mand"])):
        plan = {name: values[plan_index] for name, values in plans.items()}
        for index, seed in enumerate(seeds[:2]):
            reference = to_numpy(simulate_reference(world, plan, int(seed)))
            for name, value in reference["kpi"].items():
                np.testing.assert_equal(batched["kpi"][name][plan_index, index], value)
            for name, value in reference["state"].items():
                np.testing.assert_array_equal(batched["state"][name][plan_index, index], value)


def compare(files, config, seeds, relocate_idle_hours, shift_hours):
    city_config = config["city"]
    lat, lng = city_config["center"]
    city = CityConfig(centre_lat=lat, centre_lng=lng, h3_resolution=city_config["resolution"],
                      radius_rings=city_config["rings"], demand_levels=(1.0,), event_probability=0)
    fleet = FleetConfig(
        n_vehicles=config["fleet"]["vehicles"],
        consumption_permille_per_km=1000 * config["scenario"]["energy_wh_per_km"] /
        config["fleet"]["battery_wh"],
    )
    ops = OpsConfig(shifts=((9.0, shift_hours),))
    baseline = replace(BASELINE, relocate_idle_hours=relocate_idle_hours)
    policies = [baseline, replace(baseline, name="relocation_by_forecast", relocation_target=1)]
    report = {}
    for weekday in (0, 5):
        outputs = {}
        initial = None
        for label, path in files.items():
            for seconds in (900, 300):
                plans = plan_arrays(policies, step_seconds=seconds)
                world = build_world(city, fleet, ops, 86400 // seconds, config["seed"],
                                    learned_path=path, step_seconds=seconds, start_weekday=weekday)
                if initial is None:
                    initial = world.init
                # Hold placements, charge, faults and initial physical idle time fixed.
                world.init = {**initial, "idle": initial["idle"] * (900 // seconds)}
                result = to_numpy(simulate_batched(world, plans, seeds, chunk_scenarios=32, track_spatial=True))
                check_reference(world, plans, seeds, result)
                kpi = result["kpi"]
                lost = result["lost_by_hour_cell"]
                np.testing.assert_array_equal(lost.sum(axis=(2, 3)), kpi["lost"])
                outputs[label, seconds] = {
                    "requests": kpi["requests"],
                    "served": kpi["served"],
                    "lost": kpi["lost"],
                    "relocated": kpi["relocated"],
                    "mean_lost_by_hour": lost.sum(axis=3).mean(axis=1),
                    "mean_lost_by_cell": lost.sum(axis=2).mean(axis=1),
                }
            np.testing.assert_array_equal(outputs[label, 300]["requests"], outputs[label, 900]["requests"])
        report[str(weekday)] = {
            f"{mode}_{seconds // 60}min": {
                **{key: arr.mean(axis=1).tolist() for key, arr in metrics.items() if arr.ndim == 2},
                "loss_rate_pct": (100 * metrics["lost"].sum(axis=1) /
                                  metrics["requests"].sum(axis=1)).tolist(),
                "top_lost_hours": np.argsort(-metrics["mean_lost_by_hour"], axis=1)[:, :3].tolist(),
                "cells_with_mean_loss_at_least_half": (metrics["mean_lost_by_cell"] >= 0.5).sum(axis=1).tolist(),
            }
            for (mode, seconds), metrics in outputs.items()
        }
        for mode in files:
            difference = outputs[mode, 300]["lost"] - outputs[mode, 900]["lost"]
            rng = np.random.default_rng(config["seed"])
            samples = rng.integers(0, len(seeds), size=(3000, len(seeds)))
            ci = np.quantile(difference[:, samples].mean(axis=-1), [0.025, 0.975], axis=1).T
            report[str(weekday)][f"{mode}_5minus15_lost_ci95"] = ci.tolist()
    return {"paired_request_counts_across_steps": True, "cpu_parity": True,
            "policies": [policy.name for policy in policies], "scenario_ids": seeds.tolist(),
            "relocate_idle_hours": relocate_idle_hours, "operator_shift_hours": shift_hours,
            "days": report}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--static-control", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scenarios", default=64, type=int)
    parser.add_argument("--relocate-idle-hours", type=float, default=48)
    parser.add_argument("--shift-hours", type=float, default=4)
    args = parser.parse_args()
    if args.scenarios < 2:
        parser.error("--scenarios must be at least 2")
    if not np.isfinite(args.relocate_idle_hours) or args.relocate_idle_hours < 0:
        parser.error("--relocate-idle-hours must be finite and nonnegative")
    if not 0 < args.shift_hours <= 15:
        parser.error("--shift-hours must be positive and end by midnight")
    torch.set_num_threads(1)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = compare({"static": args.static_control, "timed": args.world}, config,
                     np.arange(args.scenarios, dtype=np.int64),
                     args.relocate_idle_hours, args.shift_hours)
    json_report(args.output, report)


if __name__ == "__main__":
    main()
