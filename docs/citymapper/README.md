# FleetTwin City Mapper (`scm`)

AI-driven synthetic urban mobility dataset generator and geographic behavior
transfer engine for FleetTwin.

The mapper learns how urban functions, time, weather and observed fleet supply
relate to rental behavior. It will transfer those relationships to a configurable
synthetic H3 city and prepare simulator inputs before individual HPC runs.

## Getting started

`scm` ships with FleetTwin as a second package. It needs Python 3.11 or later; the engine does not import it.

```sh
python -m pip install -e '.[dev,citymapper]'
python -m pytest tests/citymapper
```

The extractor of the operator's own data is not part of this repository: it is bound to the
operator's data platform and stays private. What it produces, and what `scm.projection` and `scm.behavior` read,
is a folder of clean tables (`clean/`): rides with H3 origin and destination, calendar and weather, tasks,
damage, bonus zones and app loads. Any operator that writes that folder can calibrate the models below.
See the [architecture](architecture.md) and the [roadmap](roadmap.md).

The [mobility pilot](mobility-pilot.md) profiles a private snapshot,
evaluates transferable baselines, and generates a seeded synthetic scenario
and an optional FleetTwin World input.

## City world model (schema 3)

`scm.worldmodel` builds a FleetTwin world model of a real city from
OpenStreetMap. FleetTwin loads it with `fleettwin.world_model.load_world_model`.

```sh
python -m scm.worldmodel --config configs/milan_world.yaml \
  --osm private/public-urban/nord-ovest-latest.osm.pbf \
  --output private/worldmodel-milan-v0.2 [--snapshot private/snapshot-...]
```

### Inputs

| Input | Used for | Required |
| --- | --- | --- |
| Geofabrik OSM PBF (`nord-ovest-latest.osm.pbf`) | Boundary, cells, cell attributes, road network, event venues | Yes |
| `configs/milan_world.yaml` | H3 resolution, boundary name and level, centre, depot, workshop, demand prior settings | Yes |
| Operator snapshot (`rides.parquet`, `fleet.parquet`, `weather.parquet`) | Demand fitted on the operator's rides instead of the rule-based prior | No |

The geography is built from OSM only. Operator data enter only through the optional snapshot, and only for
the demand layer. Map data © OpenStreetMap contributors (ODbL).

### Outputs

The command writes three files:

- `world_model.npz`: the input FleetTwin loads.
- `cells.geojson`: one polygon per cell with every attribute, for inspection
  in QGIS or kepler.gl.
- `report.json`: counts, network diagnostics, event venues and a summary of each
  attribute.

The real H3 cells and anything fitted on rides stay in `private/`.

### Cell set

The cell set is every H3 cell, at `h3_resolution` (default 8, about 0.74 km² and
a 460 m edge), that overlaps the OSM administrative boundary (`boundary.name`,
`boundary.admin_level`), widened by `buffer_rings` rings. Cells are sorted by
H3 index, and that order is the cell index `i` used in every array below.
The Milan world model has 302 cells, of which 181.5 km² lie inside the Comune. The public
`configs/milan_world.yaml` has no depot or workshop (they fall back to the centre cell, labelled `assumed`): the
operator's real sites stay in its private configuration.

### Per-cell arrays in `world_model.npz`

| Key | Shape | Meaning |
| --- | --- | --- |
| `cells` | `[C]` | H3 index of cell `i` |
| `cell_latlng` | `[C, 2]` | Cell centre, latitude and longitude |
| `feature_names`, `features` | `[F]`, `[C, F]` | Cell attributes, listed below |
| `in_centre` | `[C]` bool | Cell centre within `centre.radius_km` of `centre` |
| `van_distance_m`, `van_travel_s` | `[C, C]` int | Van road distance and travel time between cell centres |
| `lam_base` | `[2, 288, C]` | Expected rental requests starting in the cell per 5-minute slot (weekday, weekend) |
| `od` | `[8, C, C]` | Destination probabilities per origin for each time band (4 bands × weekday/weekend); every row sums to 1 |
| `od_band_by_slot` | `[2, 288]` | Band used in each slot |
| `trip_distance_m` | `[C, C]` | Customer trip distance |
| `trip_duration_s` | `[9, C, C]` | Customer trip duration quantiles |

Sites are given as cell indices:

- `centre_cell`;
- `depot` and `workshop`;
- `event_cells`, with their names in `event_names` (OSM stadiums, largest first).

`source_json` records where each layer came from: `observed`, `assumed` or
`learned_synthetic`.

### Cell attributes (`feature_names`)

The first 17 keep the Urban DNA schema of `scm.profiler.osm.FEATURES`, so the
SCM behavior models apply unchanged. The rest were added for the world model.

| Attribute | Unit | Definition |
| --- | --- | --- |
| `residential` | objects/km² | OSM objects with `landuse=residential` |
| `offices` | objects/km² | `landuse=office\|commercial` or any `office=*` |
| `retail` | objects/km² | `landuse=retail` or `shop=*` (except `no`, `vacant`) |
| `transit` | objects/km² | `railway=station\|halt\|subway_entrance` or `highway=bus_stop` |
| `university` | objects/km² | `amenity=university\|college` |
| `green` | objects/km² | `leisure=park\|garden\|nature_reserve` |
| `leisure` | objects/km² | `amenity=bar\|pub\|nightclub\|cinema\|theatre` |
| `density` | objects/km² | Sum of the seven function densities above |
| `centrality` | km | Straight-line distance from the configured centre (Duomo) |
| `neighbor_<function>` | objects/km² | Mean density of that function over the 6 adjacent cells, including cells outside the set |
| `accessibility` | objects/km² | `transit + neighbor_transit` |
| `cover_residential` | share 0–1 | Cell area under `landuse=residential` |
| `cover_commercial` | share 0–1 | `landuse=commercial\|retail\|office` |
| `cover_industrial` | share 0–1 | `landuse=industrial` |
| `cover_green` | share 0–1 | Parks, gardens, nature reserves, grass, forest, meadows, allotments, woods, scrub |
| `cover_water` | share 0–1 | `natural=water`, `landuse=reservoir\|basin` |
| `cover_railway` | share 0–1 | `landuse=railway` |
| `cover_building` | share 0–1 | Building footprints (`building=*`, except `no`) |
| `cover_residential_building` | share 0–1 | Footprints of apartments, houses, terraces, dormitories |
| `stops_metro` | count | `railway=station\|halt` tagged subway |
| `stops_rail` | count | Other `railway=station\|halt` |
| `stops_tram` | count | `railway=tram_stop` or light-rail stations |
| `stops_bus` | count | `highway=bus_stop` |
| `road_km_per_km2` | km/km² | Length of van-drivable roads, from motorway down to service |
| `cycleway_km_per_km2` | km/km² | Length of `highway=cycleway` |
| `inside_boundary_share` | share 0–1 | Cell area inside the administrative boundary |

Notes on the attributes:

- **Function densities** count each OSM object once at its representative
  point. They include closed ways and multipolygon relations.
- **Cover shares** come from polygon areas:
  - polygons of 5,000 m² or more are spread over cells by their H3 resolution-11
    children;
  - smaller polygons go whole to the cell holding their centroid;
  - classes can overlap (a building on residential land counts in both);
  - each share is capped at 1.
- **Stop counts** are OSM objects, not unique stations: a station mapped twice
  counts twice.
- **Road lengths** go to the cell holding each segment's midpoint. Dual
  carriageways count twice.

### Network and site details

- **Van network**: directed drivable roads (one-ways respected) in the largest
  strongly connected component. Each cell centre is snapped to the nearest
  node, and Dijkstra gives the shortest time between centres. Road geometry is
  observed. Speeds by road class are PLACEHOLDER values in
  `scm.worldmodel.osm.VAN_SPEED_KMH`.
- **Sites**: depot and workshop come from the configuration. Without a
  location they fall back to the centre cell and are labelled `assumed`.

## Days files per month

`python -m scm.behavior days` builds one file with the demand of every date in `--dates`; geography,
destinations, trip times, bonus zones and the fleet at midnight of the first day come from the `--base`
scenario. A file covering a whole year with one base therefore starts every month from the fleet of the
base's month. `configs/behavior_mesi.yaml` has one base per month (`base_gennaio` … `base_dicembre`):
build one file per month with its own base to start each month from that month's fleet.

## Transport strikes

A strike of local transport is a fact of the day, like rain and holidays. When the daily calendar of the
clean data has the columns `strike_atm_hours` (the hours on strike, written `"08:45-15:00;18:00-24:00"`) and
`strike_rail` (1 on a day with a rail strike), the demand formula takes four terms by itself:

| Term | What it is |
| --- | --- |
| `strike` | share of the hour in which local transport was on strike |
| `strike_evening` | the same share from 18:00: what the evening band adds |
| `strike:stops_metro` | the strike of the hour times the metro feature of the cell: where the rides fall |
| `rail` | a day with a rail strike and local transport running |

A calendar without those columns gives the formula of before, and a model fitted before the strikes reads
as before. `python -m scm.behavior validate-terms` shows what each term adds on days never seen in fitting;
a term stays in the default set only if it lowers the held-out deviance in most time blocks.

In the files nothing changes: the strike is inside the demand. `days` gives every real date its own strike.
A scenario or day spec can ask for one with `strike: true` (the usual hours), `strike: "HH:MM-HH:MM;..."`,
`strike: false`, or `rail_strike: true` (`configs/behavior.yaml` has the example `sciopero_giugno`). A model
fitted without the terms refuses the keys instead of ignoring them.

## Repository layout

- `configs/` defines versioned configuration.
- The operator's data extractor stays in a private repository.
- `scm/worldmodel/` builds the city world model (schema 3) from OSM.
- `scm/projection/` projects the clean ScuterData tables onto a world model in space and time
  (see [projection.md](projection.md)).
- `scm/behavior/` fits interpretable formulas (and a graph-network challenger) linking zones, time,
  weather, supply and bonus zones to rides and operations, and writes FleetTwin scenarios
  (work in progress).
- `scm/{profiler,models,mapper,generator,adapters}/` holds the urban profiler, behavior baselines, synthetic mapper, event
  generator and World adapter.
- `notebooks/` and `tests/` hold reusable analysis and verification code.
- `private/` and `synthetic/` are local work areas ignored by Git.

Keep real source data, real H3 cells, trained models and unapproved output
in the appropriate internal storage. Synthetic release requires privacy review.
