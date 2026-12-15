"""H3 cells from a boundary and per-cell attributes from an OSM extract."""

from __future__ import annotations

from collections import defaultdict

import h3
import numpy as np

from scm.profiler.osm import FUNCTIONS
from scm.worldmodel.osm import COVERS, TRANSIT_KINDS, VAN_SPEED_KMH, CYCLE_CLASSES, OsmExtract

FINE_RESOLUTION = 11  # rasterisation of large polygons (~2,150 m^2 per fine cell)


def _shape(polygons):
    polys = [h3.LatLngPoly(outer, *[i for i in inners if len(i) >= 3]) for outer, inners in polygons if len(outer) >= 3]
    if not polys:
        raise ValueError("Empty polygon")
    return h3.LatLngMultiPoly(*polys) if len(polys) > 1 else polys[0]


def boundary_cells(polygons, resolution: int, buffer_rings: int = 0) -> list[str]:
    """Cells overlapping the boundary, optionally widened by `buffer_rings`."""
    cells = set(h3.h3shape_to_cells_experimental(_shape(polygons), resolution, contain="overlap"))
    for _ in range(buffer_rings):
        cells |= {n for c in cells for n in h3.grid_disk(c, 1)}
    return sorted(cells)


def fine_shares(polygons, resolution: int) -> dict[str, float]:
    """Share of each coarse cell covered by the polygons, from fine-cell centres."""
    fine = h3.h3shape_to_cells(_shape(polygons), FINE_RESOLUTION)
    children = 7 ** (FINE_RESOLUTION - resolution)
    counts = defaultdict(int)
    for c in fine:
        counts[h3.cell_to_parent(c, resolution)] += 1
    return {cell: n / children for cell, n in counts.items()}


def _spread(area, resolution):
    """Cells receiving an area's surface, with weights summing to one."""
    if area.polygons is not None:
        try:
            shares = fine_shares(area.polygons, resolution)
        except (ValueError, h3.H3BaseException):
            shares = {}
        total = sum(shares.values())
        if total > 0:
            return {cell: s / total for cell, s in shares.items()}
    return {h3.latlng_to_cell(area.lat, area.lon, resolution): 1.0}


def profile_cells(extract: OsmExtract, cells: list[str], centre: tuple[float, float],
                  resolution: int) -> tuple[list[str], np.ndarray, dict]:
    """Feature names, a [C, F] matrix and model-ready profiles keyed by cell.

    The first block keeps the SCM Urban DNA schema (`scm.profiler.osm.FEATURES`)
    so the fitted SCM demand models apply unchanged; the rest adds surfaces,
    transit detail and road density.
    """
    index = {c: i for i, c in enumerate(cells)}
    neighbors = {c: sorted(set(h3.grid_disk(c, 1)) - {c}) for c in cells}
    support = set(cells).union(*map(set, neighbors.values()))
    counts = defaultdict(lambda: defaultdict(float))
    cover = defaultdict(lambda: defaultdict(float))
    transit = defaultdict(lambda: defaultdict(int))
    road_m = defaultdict(float)
    cycle_m = defaultdict(float)

    for lat, lon, functions, kind, _ in extract.points:
        cell = h3.latlng_to_cell(lat, lon, resolution)
        if cell in support:
            for f in functions:
                counts[cell][f] += 1
            if kind:
                transit[cell][kind] += 1
    corners = np.array([p for c in support for p in h3.cell_to_boundary(c)])
    (south, west), (north, east) = corners.min(axis=0) - 0.03, corners.max(axis=0) + 0.03
    for area in extract.areas:
        if not (south <= area.lat <= north and west <= area.lon <= east):
            continue
        cell = h3.latlng_to_cell(area.lat, area.lon, resolution)
        if area.polygons is None and cell not in support:
            continue
        # Each object counts once at its representative point (Urban DNA semantics).
        if cell in support:
            for f in area.functions:
                counts[cell][f] += 1
            if area.transit:
                transit[cell][area.transit] += 1
        if area.covers:
            for target, weight in _spread(area, resolution).items():
                if target in index:
                    for name in area.covers:
                        cover[target][name] += area.area_m2 * weight
    for road in extract.roads:
        bucket = cycle_m if road.highway in CYCLE_CLASSES else road_m
        for (la1, lo1), (la2, lo2) in zip(road.coords, road.coords[1:]):
            cell = h3.latlng_to_cell((la1 + la2) / 2, (lo1 + lo2) / 2, resolution)
            if cell in index:
                bucket[cell] += h3.great_circle_distance((la1, lo1), (la2, lo2), unit="m")

    area_km2 = {c: h3.cell_area(c, unit="km^2") for c in support}
    density = {c: {f: counts[c][f] / area_km2[c] for f in FUNCTIONS} for c in support}
    inside = fine_shares(extract.boundary, resolution)

    profiles = {}
    for c in cells:
        row = dict(density[c])
        row["density"] = sum(density[c].values())
        row["centrality"] = h3.great_circle_distance(centre, h3.cell_to_latlng(c), unit="km")
        for f in FUNCTIONS:
            row[f"neighbor_{f}"] = sum(density[n][f] for n in neighbors[c]) / len(neighbors[c])
        row["accessibility"] = row["transit"] + row["neighbor_transit"]
        for name in COVERS:
            row[f"cover_{name}"] = min(cover[c][name] / (area_km2[c] * 1e6), 1.0)
        for kind in TRANSIT_KINDS:
            row[f"stops_{kind}"] = float(transit[c][kind])
        row["road_km_per_km2"] = road_m[c] / 1000 / area_km2[c]
        row["cycleway_km_per_km2"] = cycle_m[c] / 1000 / area_km2[c]
        row["inside_boundary_share"] = min(inside.get(c, 0.0), 1.0)
        profiles[c] = row
    names = list(next(iter(profiles.values())))
    matrix = np.array([[profiles[c][n] for n in names] for c in cells], dtype=np.float64)
    return names, matrix, profiles


def venues(extract: OsmExtract, cells: list[str], resolution: int) -> list[tuple[str, str, float]]:
    """Named stadiums inside the cell set as (name, cell, area_m2), largest first."""
    index = set(cells)
    found = {}
    for area in extract.areas:
        if area.venue and area.name:
            cell = h3.latlng_to_cell(area.lat, area.lon, resolution)
            if cell in index and area.area_m2 > found.get(area.name, ("", 0))[1]:
                found[area.name] = (cell, area.area_m2)
    for lat, lon, _, _, name in extract.points:
        if name and name not in found:
            cell = h3.latlng_to_cell(lat, lon, resolution)
            if cell in index:
                found[name] = (cell, 0.0)
    return sorted(((n, c, a) for n, (c, a) in found.items()), key=lambda v: (-v[2], v[0]))


def drivable(highway: str) -> bool:
    return highway in VAN_SPEED_KMH
