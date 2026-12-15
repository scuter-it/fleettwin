# Projecting the clean Scuter data onto the hexagon map

`scm.projection` places the clean ScuterData tables on the hexagon map of a world model
(`scm.worldmodel`), in space (H3 cells of the map) and in time (5-minute slots, weekday and
weekend, plus a factor for every calendar day). It reads, it does not change, the world model.

```sh
python -m scm.projection --world private/worldmodel-milan-v0.2/world_model.npz \
  --clean ../ScuterData/clean --output private/projection-milan-v0.1
```

Inputs: `world_model.npz` (cells, `lam_base`, `od`, `od_band_by_slot`, `trip_distance_m`) and the
`clean/` folder of the ScuterData repository (`rides`, `daily`, `tasks`, `battery_swaps`,
`damage`, `bonus_zones`). Outputs, all private because they are built on real cells:
`projection.npz`, `projection_report.json` (counts, factors, provenance) and
`cells_projection.geojson` (one polygon per cell, for kepler.gl or QGIS).

## Running FleetTwin on the observed city

The projection also writes `world_model_observed.npz`: the world model with `lam_base`, `od` and
`trip_distance_m` replaced by `lam_obs`, `od_obs` and `trip_distance_obs_m`, everything else
unchanged and `source_json` marking the demand as observed. FleetTwin (PyTorch only, `main`
9bbe8f0 or later) loads it like the original:

```sh
pip install -e ../fleettwin            # in the city-mapper environment
python -m fleettwin.cli --world-model private/projection-milan-v0.1/world_model_observed.npz \
  --days 7 --vehicles 113 --plans baseline
```

## Conventions

- Cell index `i` = position in `world_model["cells"]`. Finer H3 cells map to their parent;
  cells off the map count as "outside" in the report.
- Day type 0 = weekday, 1 = Saturday, Sunday or Italian public holiday.
- Slots and bands as `scm.models.flows`: 288 slots of 5 minutes; bands 00–06, 06–11,
  11–16, 16–24 for each day type.

## Layers

| Layer | Arrays | How it is built |
| --- | --- | --- |
| Demand | `lam_obs [2,288,C]` | Daily mean of clean rides per day type × smoothed 5-minute profile × spatial share per band. The share is `(observed + K_SPACE · prior) / (n + K_SPACE)`, with the world model's `lam_base` as prior and `K_SPACE = 50` pseudo-rides |
| Destinations | `od_obs [8,C,C]` | Observed origin-destination counts per band, each row shrunk to the world model's `od` with `K_OD = 5` pseudo-trips |
| Trip distance | `trip_distance_obs_m [C,C]` | Observed median where a pair has at least 3 rides, else the world model |
| Time | `day_dates`, `day_type`, `day_factor`, `day_rides`, `day_available_vehicles`, `factor_month`, `factor_rain`, `factor_holiday` | `day_factor` = clean rides of the day / mean of its day type; `log(factor) ~ month + rain (≥ 1 mm) + holiday` by least squares |
| Battery swaps | `swap_rate_slot [2,288]`, `swap_cell_share [C]`, `swap_minutes_q`, `swap_batteries_q` | Swap visits from the battery log; position = end of the vehicle's last ride, shrunk to the demand share |
| Relocations | `relocation_od [C,C]`, `relocation_daily` | Vehicle starts more than 300 m from its previous ride end: from that end cell to the new start cell |
| Tasks | report `operations.task_daily_by_type` | Atom tasks per day and day type, by type |
| Damage | `damage_rate [C]`, `not_found_rate [C]`, `repair_days_q` | Reports per ride ending in the cell (48 h duplicates removed), shrunk to the city rate with `K_RATE = 30` pseudo ride-ends |
| Bonus zones | `zone_ids`, `zone_cell`, report `zones` | Cells whose centre lies in the zone polygon, plus the centroid cell; versions with bonus % and dates |
| Energy | `volt_drop_per_km_q` | Traction battery voltage drop per km on clean rides with telemetry |

Quantile arrays (`*_q`) hold 9 values at the levels in `quantile_levels` (5%–95%).

## Limits

- Rides are thin for a map of hundreds of cells and 288 slots: most cell-slot values come
  from the prior shape scaled by the observed volume. The pseudo-counts are the knobs; the
  report states them.
- Positions of swaps and damage are the last ride end; relocation times are unknown (only the
  two rides around the move are seen).
- Energy is a voltage drop, not yet a state of charge.
- Next step: transfer these layers from the real cells to a synthetic city through cell
  attributes (`features`), so that no real cell or ride leaves `private/`.
