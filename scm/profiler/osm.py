"""Build Urban DNA from public OSM object densities and cell geometry."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
import json

import h3

from scm.contracts import DataOrigin

FUNCTIONS = ("residential", "offices", "retail", "transit", "university", "green", "leisure")
FEATURES = FUNCTIONS + ("density", "centrality", "accessibility") + tuple(
    f"neighbor_{name}" for name in FUNCTIONS
)
MILAN_CENTER = (45.4642, 9.1900)


def categories(tags: Mapping[str, str]) -> Iterable[str]:
    landuse, amenity = tags.get("landuse"), tags.get("amenity")
    if landuse == "residential":
        yield "residential"
    if landuse in {"office", "commercial"} or "office" in tags:
        yield "offices"
    if landuse == "retail" or tags.get("shop", "no") not in {"no", "vacant"}:
        yield "retail"
    if tags.get("railway") in {"station", "halt", "subway_entrance"} or (
        tags.get("highway") == "bus_stop"
    ):
        yield "transit"
    if amenity in {"university", "college"}:
        yield "university"
    if tags.get("leisure") in {"park", "garden", "nature_reserve"}:
        yield "green"
    if amenity in {"bar", "pub", "nightclub", "cinema", "theatre"}:
        yield "leisure"


def _osm_objects(path: Path):
    if path.suffix == ".pbf":
        # Optional dependency. Cache node coordinates to disk for regional extracts.
        import osmium
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=path.parent) as temporary:
            handler = osmium.FileProcessor(str(path)).with_locations(
                f"sparse_file_array,{Path(temporary) / 'nodes.idx'}"
            ).with_filter(osmium.filter.KeyFilter("landuse", "office", "shop", "railway", "highway", "amenity", "leisure"))
            for obj in handler:
                tags = dict(obj.tags)
                if not any(categories(tags)):
                    continue
                if obj.is_node() and obj.location.valid():
                    yield obj.lat, obj.lon, tags
                elif obj.is_way():
                    coordinates = [(n.lat, n.lon) for n in obj.nodes if n.location.valid()]
                    if len(coordinates) > 1 and coordinates[0] == coordinates[-1]:
                        coordinates.pop()
                    if coordinates:
                        lat, lon = zip(*coordinates)
                        yield sum(lat) / len(lat), sum(lon) / len(lon), tags
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("remark") or not data.get("elements"):
        raise ValueError("OSM export is empty or incomplete")
    seen = set()
    for obj in data["elements"]:
        key = obj["type"], obj["id"]
        point = obj.get("center", obj)
        if key not in seen and {"lat", "lon"} <= point.keys():
            seen.add(key)
            yield float(point["lat"]), float(point["lon"]), obj.get("tags", {})


class OpenStreetMapProfiler:
    def __init__(self, source: Path):
        self.source = source

    def profile(self, cell_ids: list[str]) -> dict[str, dict[str, float]]:
        cells = sorted(set(cell_ids))
        if not cells or len({h3.get_resolution(cell) for cell in cells}) != 1:
            raise ValueError("Expected cells at a single H3 resolution")
        resolution = h3.get_resolution(cells[0])
        neighbors = {cell: sorted(set(h3.grid_disk(cell, 1)) - {cell}) for cell in cells}
        support = set(cells).union(*map(set, neighbors.values()))
        counts = defaultdict(Counter)
        latitudes, longitudes = zip(*(p for cell in support for p in h3.cell_to_boundary(cell)))
        south, north, west, east = min(latitudes), max(latitudes), min(longitudes), max(longitudes)
        for lat, lon, tags in _osm_objects(self.source):
            if south <= lat <= north and west <= lon <= east:
                cell = h3.latlng_to_cell(lat, lon, resolution)
                if cell in support:
                    counts[cell].update(categories(tags))
        if not counts or not any(counts.values()):
            raise ValueError("OSM export has no matching objects in the selected area")
        density = {
            cell: {name: counts[cell][name] / h3.cell_area(cell, unit="km^2") for name in FUNCTIONS}
            for cell in support
        }
        result = {}
        for cell in cells:
            nearby = neighbors[cell]
            feature = dict(density[cell])
            feature["density"] = sum(feature.values())
            feature["centrality"] = h3.great_circle_distance(
                MILAN_CENTER, h3.cell_to_latlng(cell), unit="km"
            )
            for name in FUNCTIONS:
                feature[f"neighbor_{name}"] = sum(density[n][name] for n in nearby) / len(nearby)
            feature["accessibility"] = feature["transit"] + feature["neighbor_transit"]
            result[cell] = feature
        return result


def profile_rows(profiles: Mapping[str, Mapping[str, float]]) -> list[dict]:
    return [
        {"cell_id": cell, **features, "data_origin": DataOrigin.OBSERVED.value}
        for cell, features in sorted(profiles.items())
    ]
