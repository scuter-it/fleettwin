"""Seeded simulation of ride outcomes, energy and basic service events."""

from dataclasses import dataclass
from datetime import UTC, datetime
from heapq import heappop, heappush

import numpy as np

from scm.contracts import DataOrigin
from scm.mapper.city import pair_distances


@dataclass(frozen=True)
class FleetScenario:
    vehicles: int
    battery_wh: float
    initial_soc: float
    charge_below_soc: float
    charge_seconds: int
    repair_seconds: int
    breakdown_probability: float
    damage_probability: float

    def __post_init__(self):
        if self.vehicles < 1 or not np.isfinite(self.battery_wh) or self.battery_wh <= 0:
            raise ValueError("Fleet needs positive size and battery capacity")
        if not 0 <= self.charge_below_soc < self.initial_soc <= 1:
            raise ValueError("SOC settings must be ordered")
        if min(self.charge_seconds, self.repair_seconds) < 1:
            raise ValueError("Service times must be positive")
        if min(self.breakdown_probability, self.damage_probability) < 0 or (
            not 0 <= self.breakdown_probability + self.damage_probability <= 1
        ):
            raise ValueError("Invalid event probabilities")


def generate(start_times, rates, cells, od, trip, energy, scenario, seed):
    rng = np.random.default_rng(seed)
    distances = pair_distances(cells)
    where = rng.choice(len(cells), scenario.vehicles, p=0.5 * od.mean(axis=0) + 0.5 / len(cells))
    charge = np.full(scenario.vehicles, scenario.battery_wh * scenario.initial_soc)
    parked = np.ones(scenario.vehicles, dtype=bool)
    pending = []
    events = []
    learned = DataOrigin.LEARNED_SYNTHETIC.value
    rule = DataOrigin.RULE_BASED.value

    def event(kind, second, origin, vehicle=None, **extra):
        events.append({
            "event_type": kind, "timestamp_utc": datetime.fromtimestamp(second, UTC),
            "origin_h3": cells[origin], "vehicle_id": None if vehicle is None else f"synthetic-{vehicle:05d}",
            "destination_h3": None, "distance_m": None, "duration_s": None,
            "energy_wh": None, "soc_wh": None, "energy_origin": None, "data_origin": rule, **extra,
        })

    def schedule(second, vehicle, kind, cell):
        heappush(pending, (second, int(vehicle), kind, int(cell)))

    def advance(second):
        while pending and pending[0][0] <= second:
            end, vehicle, kind, cell = heappop(pending)
            where[vehicle] = cell
            if kind == "rental_end":
                event(kind, end, cell, vehicle, soc_wh=float(charge[vehicle]))
                draw = rng.random()
                if draw < scenario.breakdown_probability + scenario.damage_probability:
                    fault = "breakdown" if draw < scenario.breakdown_probability else "damage"
                    event(fault, end, cell, vehicle)
                    event("repair_start", end, cell, vehicle)
                    schedule(end + scenario.repair_seconds, vehicle, "repair_end", cell)
                    continue
            else:
                if kind == "charge_end":
                    charge[vehicle] = scenario.battery_wh
                event(kind, end, cell, vehicle, soc_wh=float(charge[vehicle]))
            if charge[vehicle] <= scenario.battery_wh * scenario.charge_below_soc:
                event("charge_start", end, cell, vehicle)
                schedule(end + scenario.charge_seconds, vehicle, "charge_end", cell)
            else:
                parked[vehicle] = True

    if rates.shape != (len(start_times), len(cells)) or od.shape != (len(cells), len(cells)):
        raise ValueError("Scenario rate or destination shape does not match the city")
    for vehicle, origin in enumerate(where):
        event("fleet_initialized", start_times[0].timestamp(), origin, vehicle, soc_wh=float(charge[vehicle]))
    for instant, quarter_rates in zip(start_times, rates):
        counts = rng.poisson(quarter_rates)
        origins = np.repeat(np.arange(len(cells)), counts)
        arrivals = sorted(zip(rng.integers(int(instant.timestamp()), int(instant.timestamp()) + 900, len(origins)),
                              rng.permutation(origins)))
        for second, origin in arrivals:
            second = int(second)
            advance(second)
            dest = rng.choice(len(cells), p=od[origin])
            distance_m, duration_s = trip.sample_trip(distances[origin, dest], rng)
            consumed = energy.consumption_wh(distance_m)
            candidates = np.flatnonzero(parked & (where == origin) & (charge >= consumed))
            if not len(candidates):
                event("unassigned_synthetic_intent", second, origin, data_origin=rule)
                continue
            vehicle = int(candidates[np.argmax(charge[candidates])])
            parked[vehicle] = False
            charge[vehicle] -= consumed
            duration = int(np.ceil(duration_s))
            event("rental_start", second, origin, vehicle, destination_h3=cells[dest],
                  distance_m=distance_m, duration_s=duration, energy_wh=consumed,
                  soc_wh=float(charge[vehicle]), data_origin=learned, energy_origin=DataOrigin.ASSUMED.value)
            schedule(second + duration, vehicle, "rental_end", dest)
    advance(float("inf"))
    return events
