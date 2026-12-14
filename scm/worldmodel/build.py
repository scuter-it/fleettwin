"""Build a city world model (schema 3) for FleetTwin from OpenStreetMap.

    python -m scm.worldmodel --config configs/milan_world.yaml \\
        --osm private/public-urban/nord-ovest-latest.osm.pbf \\
        --output private/worldmodel-milan-v0.1 [--snapshot private/snapshot-...]

Schema 3 extends the timed tables of schema 2 with the geography FleetTwin
used to invent: the real cell set, cell attributes, centre, depot, workshop,
event venues and road-network van distances and travel times.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h3
import numpy as np
import yaml

from scm.worldmodel.cells import boundary_cells, profile_cells, venues
from scm.worldmodel.demand import fitted_tables, prior_tables
from scm.worldmodel.network import build_graph, cell_matrices
from scm.worldmodel.osm import read_osm

SCHEMA_VERSION = 3
STEP_SECONDS = 300


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def nearest_cell(cells, lat, lng):
    return int(np.argmin([h3.great_circle_distance((lat, lng), h3.cell_to_latlng(c)) for c in cells]))


def assemble(extract, cfg, snapshot=None, log=print):
    res = cfg["h3_resolution"]
    centre_cfg = cfg["centre"]
    centre = (centre_cfg["lat"], centre_cfg["lng"])
    cells = boundary_cells(extract.boundary, res, cfg["boundary"].get("buffer_rings", 0))
    log(f"{len(cells)} cells")
    names, features, profiles = profile_cells(extract, cells, centre, res)
    log("cell attributes done")
    coords, dist, travel = build_graph(extract.roads)
    van_m, van_s, network = cell_matrices(coords, dist, travel, cells)
    log("road network done")

    centre_index = nearest_cell(cells, *centre)
    in_centre = np.array([h3.great_circle_distance(centre, h3.cell_to_latlng(c)) <= centre_cfg["radius_km"]
                          for c in cells])
    sites, origins = {}, {}
    for site in ("depot", "workshop"):
        spec = cfg.get(site) or {}
        if "lat" in spec:
            sites[site] = nearest_cell(cells, spec["lat"], spec["lng"])
            origins[site] = spec.get("data_origin", "assumed")
        else:
            sites[site] = centre_index
            origins[site] = "assumed: centre cell, location not provided"
    found = venues(extract, cells, res)
    if not found:
        found = [("synthetic venue", cells[centre_index], 0.0)]
    event_names = [n for n, _, _ in found]
    event_cells = np.array([cells.index(c) for _, c, _ in found])

    if snapshot is not None:
        from scm.mobility import load_inputs
        from scm.models.baseline import calendar

        rides, start, stop, weather, fleet = load_inputs(snapshot)
        demand, demand_report = fitted_tables(rides, profiles, cells, calendar(start, stop), weather, fleet,
                                              cfg["demand"].get("daily_intents_override"))
        demand_origin = "learned_synthetic"
    else:
        demand = prior_tables(profiles, cells, van_m.copy(), cfg)
        demand_report = {"daily_intents": cfg["demand"]["daily_intents"]}
        demand_origin = "assumed"
    log("demand done")

    tables = {
        "schema_version": SCHEMA_VERSION, "step_seconds": STEP_SECONDS,
        "cells": np.array(cells), "cell_latlng": np.array([h3.cell_to_latlng(c) for c in cells]),
        "feature_names": np.array(names), "features": features,
        "centre_cell": centre_index, "in_centre": in_centre,
        "depot": sites["depot"], "workshop": sites["workshop"],
        "event_cells": event_cells, "event_names": np.array(event_names),
        "van_distance_m": np.rint(van_m).astype(np.int64),
        "van_travel_s": np.rint(van_s).astype(np.int64),
        **demand,
    }
    layers = {
        "cells": "observed: OSM administrative boundary",
        "features": "observed: OSM objects and surfaces",
        "van_network": "observed geometry, assumed speeds by road class",
        "centre": "assumed: radius around configured centre",
        "depot": origins["depot"], "workshop": origins["workshop"],
        "event_cells": "observed: OSM stadiums",
        "demand": demand_origin,
    }
    report = {
        "cells": len(cells), "in_centre_cells": int(in_centre.sum()),
        "boundary_area_km2": float(sum(p["inside_boundary_share"] * h3.cell_area(c, unit="km^2")
                                       for c, p in profiles.items())),
        "network": network, "demand": demand_report, "layers": layers,
        "event_venues": [{"name": n, "cell": c, "area_m2": a} for n, c, a in found[:10]],
        "feature_summary": {n: {"mean": float(features[:, i].mean()), "max": float(features[:, i].max())}
                            for i, n in enumerate(names)},
    }
    return tables, report


def geojson(tables):
    names = tables["feature_names"].tolist()
    feats = []
    for i, cell in enumerate(tables["cells"].tolist()):
        ring = [[lng, lat] for lat, lng in h3.cell_to_boundary(cell)]
        props = {"cell": cell, "index": i, "in_centre": bool(tables["in_centre"][i]),
                 "origin_rate_weekday": float(tables["lam_base"][0, :, i].sum())}
        props.update({n: round(float(v), 4) for n, v in zip(names, tables["features"][i])})
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]}})
    return {"type": "FeatureCollection", "features": feats}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--osm", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--snapshot", type=Path, help="private extractor snapshot; without it demand is a prior")
    args = ap.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    log = lambda msg: print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)
    extract = read_osm(args.osm, cfg["screening_bounds"], cfg["boundary"]["name"],
                       str(cfg["boundary"]["admin_level"]))
    log(f"OSM read: {len(extract.points)} points, {len(extract.areas)} areas, {len(extract.roads)} roads")
    tables, report = assemble(extract, cfg, args.snapshot, log)
    report["source"] = {"osm": args.osm.name, "osm_sha256": sha256(args.osm),
                        "config": cfg, "snapshot": None if args.snapshot is None else args.snapshot.name}
    tables["source_json"] = np.array(json.dumps(report["source"] | {"layers": report["layers"]}))
    args.output.mkdir(mode=0o700, parents=True)
    np.savez_compressed(args.output / "world_model.npz", **tables)
    (args.output / "cells.geojson").write_text(json.dumps(geojson(tables)), encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                                             encoding="utf-8")
    log(f"written to {args.output}")


if __name__ == "__main__":
    main()
