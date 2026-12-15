# Architecture

| Component | Input | Output |
| --- | --- | --- |
| ScuterDataExtractor (private repository) | Allowlisted exports from the operator data platform | Private Parquet tables, provenance and quality report |
| UrbanProfiler | Real H3 cells, land use and optional OpenStreetMap features | Urban DNA features for each cell |
| MobilityBehaviorModel | Observed rentals, Urban DNA and contextual data | DemandModel, DestinationModel, TripModel and EnergyModel |
| SyntheticCityMapper | Seed, urban layout parameters and the same feature schema | Synthetic H3 cells and their feature vectors |
| SyntheticDatasetGenerator | Synthetic city and learned distributions | Seeded synthetic events with event-level provenance |
| FleetTwinWorldAdapter | Synthetic city and precalculated distributions | Shared World inputs for NumPy and PyTorch |

Urban DNA will describe residential, office, retail, transit, university, green
space and nightlife functions alongside density, centrality, accessibility and
nearby cells. The transfer uses those features. Real cell identifiers and
individual trips remain internal.

DemandModel first estimates observed rental intensity. Inferring unmet demand
requires additional identification assumptions or suitable data. FleetIntel is
the sole fleet availability source, with daily resolution for the verified window.
Task, damage, breakdown and other operational events follow simulator rules
until suitable calibration data become available. Evaluate baseline statistical
models alongside neural models using temporal and spatial holdouts. Fit features
and preprocessing within each training split.

## FleetTwin integration

The existing World is shared by the NumPy and PyTorch engines. The adapter will
build the `parametric` or `learned` World before simulation. Confirm the exact
upstream contracts for `lam_base`, `poisson_thr`, `od_flat`, `forecast_milli`,
`trip_permille` and `initial_fleet()` before binding the learned output. Cover
table shapes and integer rounding, seeds and RNG parity in integration tests.
Version the adapter against a tested upstream revision.

## Data boundaries

| Layer | Contents | Access |
| --- | --- | --- |
| Scuter Private Dataset | Real rentals, fleet and weather, including derived real H3 cells | Internal only |
| Mobility Behavior Model | Fitted models and learned distributions | Internal only |
| FleetTwin Synthetic City Dataset | Artificial events and synthetic geography | Privacy review before external sharing |

`data_origin` values are `observed`, `learned_synthetic`, `rule_based` and
`assumed`. Synthetic generation must avoid one-to-one mapping to real trips.
Review geographic overlap, rare patterns and memorization before external release.
