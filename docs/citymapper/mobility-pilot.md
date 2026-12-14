# Urban profiling and mobility pilot

Install the mobility dependencies and run the pilot with a vetted internal
Scuter snapshot and a public OpenStreetMap extract. The initial run used the
Geofabrik Nord-Ovest 2026-11-25 PBF. Keep the downloaded extract and the output
tables outside version control. The validation report captures the extract URL
and SHA-256.

```sh
python -m pip install -e '.[mobility,test]'
python -m scm.mobility \
  --snapshot private/snapshot-2026-11-26-v0.1-km \
  --osm private/public-urban/nord-ovest.osm.pbf \
  --osm-source https://download.geofabrik.de/europe/italy/nord-ovest/nord-ovest-261125.osm.pbf \
  --config configs/synthetic.yaml \
  --private-output private/mobility-v0.2 \
  --synthetic-output synthetic/pilot-v0.2
```

## Urban DNA

Each H3 cell gets seven functional densities from OpenStreetMap. These cover
residential use, offices, retail, transit, universities, green space and leisure.
The profile adds distance to the city center, an object-density proxy, transit
accessibility and neighboring cell averages. A way contributes once at its
representative point. The PBF reader excludes relations. Densities measure
tagged objects rather than land area, population or service capacity. The
protocol also accepts a complete Overpass JSON extract with centers.

Map data © OpenStreetMap contributors. Geofabrik provides the regional extract.
See [OpenStreetMap copyright and licensing](https://www.openstreetmap.org/copyright).

## Baselines and holdouts

- A Poisson model estimates spatial shares of observed rentals from Urban DNA.
  The comparison includes uniform shares and a small, seeded MLP trained on
  the same features. A separate Poisson daily model uses weekdays, daily
  weather and daily FleetIntel availability. Missing covariates use training
  medians and explicit masks.
- Destination choice uses a distance penalty and destination Urban DNA.
  Compare it with a gravity model using distance alone.
- A distance-conditioned log-linear model estimates trip length and duration.
  Compare it with training medians. Simulation adds bounded residual
  variability and enforces a minimum length and duration.
- Battery use comes from a configurable Wh/km assumption. Energy telemetry
  calibration is a separate milestone.

The footprint is fixed from the first 45 complete local days and those days
are excluded from model fitting. The final 60 days are held out. For the
geographical comparison, an H3 parent block is excluded from fitting and
evaluated on its origins in the temporal holdout. Trips outside the fixed
footprint are counted separately. The current OSM extract provides static
covariates for both periods. Aligning historical weather by its date label
and using realized same-day fleet supply makes the daily comparison a
retrospective benchmark. Operational forecasting needs time-available inputs
and dated urban features. FleetIntel measures citywide daily availability;
the model does not infer cell-level supply or unmet demand.

## Synthetic and simulator outputs

The default scenario builds an independent 217-cell H3 city. A fixed scenario
volume combines with transferred spatial and quarter-hour shares. The pilot
allocates intents to synthetic vehicles, accounts for trip duration and battery
use, and simulates damage, breakdowns, repairs and charging. Unassigned
synthetic intents are scenario outcomes. Provenance is recorded for events
and energy. Synthetic outputs remain pending privacy review.

The `fleet_twin_world.npz` file contains a canonical one-day `lam_base`, OD
probabilities and representative trip distances. The adapter reorders cells
to FleetTwin's upstream indices, constructs integer Poisson thresholds, OD
thresholds, demand forecasts and trip SOC consumption, and uses upstream
`initial_fleet()`. The parametric path delegates to upstream unchanged.

```python
from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from scm.adapters.world import build_world

city = CityConfig(centre_lat=43.60, centre_lng=3.88, radius_rings=8)
fleet = FleetConfig(n_vehicles=130, consumption_permille_per_km=1000 * 45 / 1400)
world = build_world(
    city, fleet, OpsConfig(), n_steps=96, scenario_seed=17,
    learned_path="synthetic/pilot-v0.2/fleet_twin_world.npz",
)
```

Run parity tests with the upstream FleetTwin revision
`9bbe8f0` (PyTorch only; the adapter converts its NumPy tables to CPU tensors).
The World adapter shares scenario RNG and tables across the engines. The
pilot event timeline remains separate from upstream step-based operations.
Scientific calibration, disclosure risk review, and GPU/HPC performance
validation require further runs.
