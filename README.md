# FleetTwin

FleetTwin scores operational plans for a shared light-vehicle fleet under demand uncertainty. It simulates K candidate plans against M sampled demand scenarios over a 24-hour horizon and reports, for each plan, the mean and 10th–90th percentiles of operational KPIs.

The simulator is parametric, not learned. The repository contains a readable reference simulator and a batched one that must reproduce it exactly. Both are written in PyTorch and run on CPU or GPU. All data is synthetic; nothing here depends on proprietary data or code.

Status: v0.1, first working version. It has not yet been optimised or run at scale on GPUs.

## What it models

A single operator with one van works in shifts. Tasks follow today's single-pass priority heuristic:

1. **Incidents.** Damaged vehicles are recovered to the workshop. The van has two slots, so the nearest other vehicle needing workshop work is collected on the same trip.
2. **Battery swaps.** Mandatory below a threshold (default 30%). At each stop, nearby vehicles below a second threshold (default 40%) are swapped as well, while batteries last. The van reloads at the depot when empty.
3. **On-site repairs.** Flat tyres, broken parts, cleaning.
4. **Relocation.** Vehicles idle for longer than a threshold (default 48 h) and outside the centre are moved, two at a time, towards the centre or towards the cells with the largest forecast demand deficit.

Within a priority class the operator takes the nearest task. A softer variant trades class against distance. Plans are variants of these thresholds and choices; `fleettwin.plans.plan_grid()` builds 36 of them, with the baseline first.

### What a plan is judged on

Each (plan, scenario) run reports operational metrics (vehicles moved and interventions per shift hour, share of requests served, requests lost, operator km, low-battery vehicle-hours) and two business objectives:

- **Turnover:** rides per in-service vehicle per day. A vehicle is in service when it can be rented or is on a ride.
- **Margin:** ride revenue minus logistics cost, per 30-day month. It needs the operator's money values (`--revenue-per-ride`, `--cost-per-shift-hour` for operator, mechanic and van together, `--cost-per-van-km`). Without them the money columns are left out; there are no default prices.

`--objective moved|service|turnover|margin` chooses which one ranks the plans.

Demand is Poisson per H3 cell and 15-minute step, with scenario-level demand levels and an optional event spike at a venue. Trip destinations follow a gravity-style origin-destination model. Rentals match requests to available vehicles in the same cell, most-charged first (with `--walk-rings 1`, also in the six neighbouring cells, for the share `--walk-probability` of unserved requests). See [docs/model.md](docs/model.md) for the full model and its simplifications.

## City world model input

The world model is built by city-mapper, the package `scm` that ships with this repository
(`pip install -e '.[citymapper]'`, Python 3.11+): see [docs/citymapper/README.md](docs/citymapper/README.md).
The engine does not import it (`tests/test_core_independent.py`).

By default, `build_world` generates a synthetic disk-shaped city. FleetTwin can
instead load a city world model (schema 3 or 4, a `.npz` file) exported by the
Synthetic City Mapper (SCM), for example Milan built from OpenStreetMap:

```bash
python -m fleettwin.cli --world-model path/to/world_model.npz \
    --days 2 --start-weekday 4 --step-seconds 300 --backend torch --device cuda
```

```python
from fleettwin.world_model import load_world_model
world = load_world_model(path, FleetConfig(n_vehicles=130), OpsConfig(), CityConfig(),
                         days=1, step_seconds=300, start_weekday=0, event_index=0)
```

### Users caught by the vehicles of their cell (schema 4, proposal)

A schema-4 file is a schema-3 file plus `capture_q` (0 < q <= 1). `lam_base` and `lam_days` are then users:
each request finds one of the n available vehicles of its cell with probability 1 - (1 - q)**n, n at the start
of the step. The draw uses its own counter-based stream (`rng.CAPTURE`), so every plan sees the same users. A
request that finds none is unserved, exactly like a request in a cell with no vehicle: it may walk to a
neighbouring cell (`walk_rings`, `walk_probability`) or is lost.

- q = 1 and schema-3 files are today's model, bit for bit: the draw is skipped.
- A reader that only knows schema 3 refuses schema-4 files. It cannot read their users as "served whenever a
  vehicle is there" without an error.
- q is measured upstream (city-mapper `python -m scm.behavior capture`, from Atom app loads per hour, Aug–Nov
  2026, cells with 1–5 vehicles): 0.45, 95% interval 0.35–0.55.
- Tests: `tests/test_cattura_utenti.py`. Both engines agree in the four mode/device combinations, q = 1 changes
  nothing, and a lower q serves a smaller share of the same requests.

### What the file supplies

The file fixes the context:

- the cell set, which can have any shape;
- van road distances and travel times;
- the centre, depot, workshop and event venues;
- 5-minute demand on weekdays and weekends;
- origin–destination probabilities by time band;
- trip distances and durations.

FleetTwin still generates the scenarios on top of it, with the same
counter-based random numbers:

- demand levels and event variants;
- Poisson requests;
- destinations, durations and faults.

Fleet size, battery, fault rates and shifts still come from `FleetConfig` and
`OpsConfig`; the CLI sets the main ones (`--shift`, `--van-batteries`,
`--consumption-permille-per-km`, `--min-rentable-permille`). `OpsConfig.van_speed_kmh` is unused, because travel times come
from the file. Of `CityConfig`, only the scenario settings are used.

### Cells

Cell `i` is `cells[i]`, an H3 index. Every per-cell array uses that order.

| Key | Shape | Loaded as | Meaning |
| --- | --- | --- | --- |
| `cells` | `[C]` str | `World.cells` | H3 index |
| `features`, `feature_names` | `[C, F]`, `[F]` | `World.cell_features`, `World.feature_names` | Cell attributes (descriptive; the engines do not read them) |
| `in_centre` | `[C]` bool | `World.in_centre` | Centre cells, the target of relocation |
| `centre_cell` | int | `World.ring` | `ring[i]` is the H3 grid distance from the centre cell |
| `depot`, `workshop` | int | `World.depot`, `World.workshop` | Site cell indices |
| `event_cells`, `event_names` | `[E]` | `World.event_cell`, `World.event_cells` | Venues; `event_index` picks the active one |
| `van_distance_m`, `van_travel_s` | `[C, C]` int | `World.dist_m`, `World.travel_s` (flattened) | Van road distance and time |
| `lam_base` | `[2, 288, C]` | `World.poisson_thr`, `World.forecast_milli` | Requests per 5-minute slot, weekday and weekend |
| `od`, `od_band_by_slot` | `[B, C, C]`, `[2, 288]` | `World.od_flat`, `World.od_band_by_step` | Destination probabilities by band |
| `trip_distance_m` | `[C, C]` | `World.trip_permille` | Battery use per trip |
| `trip_duration_s` | `[Q, C, C]` | `World.trip_duration_steps` | Trip duration quantiles |
| `source_json` | str | `World.source` | Origin of each layer: `observed`, `assumed` or `learned_synthetic` |
| `initial_vehicles` (optional) | `[C]` float | `World.init["cell"]` | Where the fleet starts: vehicles are placed in proportion to these weights, without randomness (largest remainder). Without it, half follow demand and half are spread uniformly at random |

The attribute list in `feature_names` is defined by the producer. For the SCM
Milan model, it has 32 attributes:

- Urban DNA function densities and their neighbour means;
- centrality and accessibility;
- land-cover shares;
- transit stops by type;
- road and cycleway density;
- the share of each cell inside the boundary.

The SCM README defines each attribute. The loader rejects a file with the
wrong schema, missing keys, inconsistent shapes, invalid probabilities, or site
indices out of range.

The `.npz` file is written by NumPy upstream, but FleetTwin does not need
NumPy to read it: `fleettwin.npz` parses the archive with the standard library
and builds PyTorch tensors. It reads `float64`, `float32`, `int64`, `int32`,
`bool` and unicode string arrays. The integer tables (Poisson thresholds,
origin–destination thresholds, trip battery use and durations, forecasts) are
computed with the same dtypes and order of operations as the earlier NumPy
loader, so they are identical to it.

## Design choices for GPU execution

- **State layout.** One integer tensor per attribute, shape `[K*M, V]`: cell, state of charge (per mille), idle steps, fault level, busy-until step.
- **Counter-based random numbers.** Every draw is a hash of (seed, stream, scenario, step, cell or vehicle). Draws need no stored state, are identical on CPU and GPU, and are shared by all plans for the same scenario (common random numbers).
- **Integer arithmetic throughout.** Distances in metres, times in seconds, probabilities as thresholds on 32-bit uniforms. The batched result equals the reference bit for bit, so correctness is tested exactly, not to a tolerance.
- **Independent scenario chunks.** Scenarios are independent and can be processed in chunks. The same split is the basis for distributing work across GPUs.

## Quick start

```bash
pip install -e ".[dev]"
pytest                                   # equivalence and invariant tests
python -m fleettwin.cli --backend reference --scenarios 16
python -m fleettwin.cli --backend torch --device cuda --scenarios 1024
python -m fleettwin.cli --objective turnover          # rank plans by rides per vehicle per day
```

## Docker

The default image uses PyTorch with CUDA 13 and runs on NVIDIA GPUs, including Jetson with JetPack 7. The CPU-only image is smaller.

```bash
docker build -t fleettwin .
docker build -t fleettwin --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .   # CPU only
docker run --rm --gpus all fleettwin python -m pytest -q
docker run --rm --gpus all fleettwin python -m fleettwin.cli --device cuda --scenarios 1024
```

## Benchmarks

```bash
python benchmarks/bench.py --backend reference --plans 36 --scenarios 32
python benchmarks/bench.py --backend torch --device cuda --plans 36 --scenarios 64,256,1024
```

Each run appends a JSON line to `results/bench.jsonl`, recording sizes, timings and hardware. Profile the batched simulator with Nsight Systems; the step loop is annotated with NVTX ranges:

```bash
nsys profile -t cuda,nvtx -o fleettwin python benchmarks/bench.py \
    --backend torch --device cuda --plans 36 --scenarios 256 --repeat 1
```

| Backend | Hardware | Vehicles | Time per (plan, scenario) |
| --- | --- | --- | --- |
| Reference (v0.1, NumPy) | 1 vCPU, x86_64 | 200 | 22.5 ms |
| Reference (v0.1, NumPy) | 1 vCPU, x86_64 | 1,000 | 41.5 ms |
| PyTorch batched, 256 scenarios | Jetson Orin Nano Super, 6-core Arm CPU | 200 | 2.14 ms |
| PyTorch batched, 256 scenarios | Jetson Orin Nano Super, GPU | 200 | 0.50 ms |
| PyTorch batched, 1,024 scenarios | Jetson Orin Nano Super, GPU | 200 | 0.49 ms |

Jetson figures: 36 plans, Docker image with PyTorch 2.14.1 and CUDA 13.0 on JetPack 7.2. CPU and GPU give identical KPIs. GPU throughput stops growing at about 2,000 (plan, scenario) pairs per second from 256 scenarios up, because the Python time loop launches many small kernels.

## Known limitations of v0.1

- The time loop runs in Python, with many small kernels per step. Removing this overhead is the first optimisation target.
- Reductions over scenarios run on the host.
- Operator routing is greedy, nearest task first.
- Every parameter in `fleettwin/config.py` marked PLACEHOLDER is synthetic.
- No demand forecaster yet. Demand rates are synthetic, or come from a world model file whose `source_json` states their origin.

## Licence

Apache License 2.0; see [LICENSE](LICENSE). Copyright 2026 Scuter S.r.l.
