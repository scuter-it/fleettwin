"""Read a city's boundary, urban objects and road network from an OpenStreetMap PBF.

One pass with pyosmium assembles areas (closed ways and multipolygon relations),
so land use, parks and buildings drawn as relations are included. Everything
outside a coarse screening box is dropped while reading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from scm.profiler.osm import categories

READ_KEYS = ("landuse", "leisure", "building", "amenity", "natural", "shop", "office",
             "railway", "public_transport", "highway", "boundary", "station")

# Van speeds by road class, km/h. PLACEHOLDER: urban averages, to calibrate on van GPS.
VAN_SPEED_KMH = {
    "motorway": 50, "motorway_link": 40, "trunk": 40, "trunk_link": 30,
    "primary": 28, "primary_link": 25, "secondary": 26, "secondary_link": 22,
    "tertiary": 24, "tertiary_link": 20, "unclassified": 20, "residential": 18,
    "living_street": 10, "service": 10,
}
CYCLE_CLASSES = {"cycleway"}

GREEN_LANDUSE = {"grass", "forest", "meadow", "recreation_ground", "village_green", "allotments"}
GREEN_LEISURE = {"park", "garden", "nature_reserve"}
GREEN_NATURAL = {"wood", "grassland", "scrub"}
RESIDENTIAL_BUILDINGS = {"apartments", "residential", "house", "detached", "semidetached_house",
                         "terrace", "dormitory"}
COVERS = ("residential", "commercial", "industrial", "green", "water", "railway",
          "building", "residential_building")
TRANSIT_KINDS = ("metro", "rail", "tram", "bus")


def cover_classes(tags) -> set[str]:
    landuse, leisure, natural = tags.get("landuse"), tags.get("leisure"), tags.get("natural")
    result = set()
    if landuse == "residential":
        result.add("residential")
    if landuse in {"commercial", "retail", "office"}:
        result.add("commercial")
    if landuse == "industrial":
        result.add("industrial")
    if landuse in GREEN_LANDUSE or leisure in GREEN_LEISURE or natural in GREEN_NATURAL:
        result.add("green")
    if natural == "water" or landuse in {"reservoir", "basin"}:
        result.add("water")
    if landuse == "railway":
        result.add("railway")
    building = tags.get("building")
    if building and building != "no":
        result.add("building")
        if building in RESIDENTIAL_BUILDINGS:
            result.add("residential_building")
    return result


def transit_kind(tags) -> str | None:
    railway = tags.get("railway")
    if railway in {"station", "halt"}:
        if tags.get("station") == "subway" or tags.get("subway") == "yes":
            return "metro"
        if tags.get("station") == "light_rail" or tags.get("tram") == "yes":
            return "tram"
        return "rail"
    if railway == "tram_stop":
        return "tram"
    if tags.get("highway") == "bus_stop":
        return "bus"
    return None


def local_xy(lat, lon, lat0):
    """Equirectangular projection in metres around latitude lat0 (city scale)."""
    return lon * 111_320.0 * math.cos(math.radians(lat0)), lat * 110_574.0


def ring_area_centroid(ring, lat0):
    """Signed-area-free polygon area (m^2) and centroid (lat, lon) of one ring."""
    if len(ring) < 3:
        return 0.0, None
    pts = [local_xy(lat, lon, lat0) for lat, lon in ring]
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        cross = x1 * y2 - x2 * y1
        a += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(a) < 1e-9:
        return 0.0, None
    cx, cy = cx / (3 * a), cy / (3 * a)
    lon = cx / (111_320.0 * math.cos(math.radians(lat0)))
    return abs(a) / 2, (cy / 110_574.0, lon)


@dataclass
class Area:
    lat: float
    lon: float
    area_m2: float
    functions: frozenset
    covers: frozenset
    transit: str | None
    polygons: list | None  # [(outer, [inner, ...]), ...] in (lat, lon), kept for large areas
    name: str | None = None
    venue: bool = False


@dataclass
class Road:
    highway: str
    oneway: int  # 1 forward, -1 reverse, 0 both directions
    refs: list
    coords: list  # [(lat, lon)]


@dataclass
class OsmExtract:
    source: str
    boundary: list = field(default_factory=list)   # [(outer, [inner, ...])]
    points: list = field(default_factory=list)     # [(lat, lon, functions, transit, venue_name)]
    areas: list = field(default_factory=list)
    roads: list = field(default_factory=list)


def _oneway(tags) -> int:
    value = tags.get("oneway")
    if value in {"yes", "true", "1"}:
        return 1
    if value == "-1":
        return -1
    if value == "no":
        return 0
    if tags.get("junction") in {"roundabout", "circular"} or tags.get("highway") in {"motorway", "motorway_link"}:
        return 1
    return 0


def read_osm(path: Path, bounds: dict, boundary_name: str, admin_level: str,
             keep_polygon_m2: float = 5_000.0) -> OsmExtract:
    """Extract objects inside `bounds` (south/north/west/east) in a single pass."""
    import osmium

    south, north, west, east = bounds["south"], bounds["north"], bounds["west"], bounds["east"]
    lat0 = (south + north) / 2
    inside = lambda lat, lon: south <= lat <= north and west <= lon <= east
    out = OsmExtract(source=str(path))

    class Handler(osmium.SimpleHandler):
        def node(self, n):
            if not n.location.valid() or not inside(n.location.lat, n.location.lon):
                return
            tags = n.tags
            functions = frozenset(categories(tags))
            kind = transit_kind(tags)
            venue = tags.get("name") if tags.get("leisure") == "stadium" else None
            if functions or kind or venue:
                out.points.append((n.location.lat, n.location.lon, functions, kind, venue))

        def way(self, w):
            tags = w.tags
            highway = tags.get("highway")
            if highway not in VAN_SPEED_KMH and highway not in CYCLE_CLASSES:
                return
            if tags.get("area") == "yes" or tags.get("access") in {"private", "no"}:
                return
            refs, coords = [], []
            for n in w.nodes:
                if not n.location.valid():
                    return
                refs.append(n.ref)
                coords.append((n.lat, n.lon))
            if len(refs) > 1 and any(inside(lat, lon) for lat, lon in coords):
                out.roads.append(Road(highway, _oneway(tags), refs, coords))

        def area(self, a):
            tags = a.tags
            rings = []
            for outer in a.outer_rings():
                o = [(n.lat, n.lon) for n in outer]
                rings.append((o, [[(n.lat, n.lon) for n in inner] for inner in a.inner_rings(outer)]))
            if not rings or not rings[0][0]:
                return
            lat, lon = rings[0][0][0]
            if not inside(lat, lon):
                return
            if (tags.get("boundary") == "administrative" and tags.get("admin_level") == admin_level
                    and tags.get("name") == boundary_name):
                out.boundary.extend(rings)
                return
            functions = frozenset(categories(tags))
            covers = frozenset(cover_classes(tags))
            kind = transit_kind(tags)
            venue = tags.get("leisure") == "stadium"
            if not (functions or covers or kind or venue):
                return
            total, cx, cy = 0.0, 0.0, 0.0
            for outer, inners in rings:
                area_o, centre = ring_area_centroid(outer, lat0)
                holes = sum(ring_area_centroid(i, lat0)[0] for i in inners)
                net = max(area_o - holes, 0.0)
                if centre is not None and net > 0:
                    total += net
                    cx += centre[0] * net
                    cy += centre[1] * net
            if total <= 0:
                cx, cy = lat, lon
            else:
                cx, cy = cx / total, cy / total
            out.areas.append(Area(
                cx, cy, total, functions, covers, kind,
                rings if total >= keep_polygon_m2 else None,
                tags.get("name"), venue,
            ))

    with TemporaryDirectory(dir=path.parent) as tmp:
        Handler().apply_file(str(path), locations=True, idx=f"sparse_file_array,{Path(tmp) / 'nodes.idx'}",
                             filters=[osmium.filter.KeyFilter(*READ_KEYS)])
    if not out.boundary:
        raise ValueError(f"No administrative boundary '{boundary_name}' (admin_level {admin_level}) in the extract")
    return out
