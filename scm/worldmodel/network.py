"""Cell-to-cell road distances and van travel times on the OSM drivable network."""

from __future__ import annotations

import h3
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from scm.worldmodel.osm import VAN_SPEED_KMH, local_xy


def build_graph(roads, speeds=VAN_SPEED_KMH):
    """Directed graph over road nodes: (lat/lon per node, metres matrix, seconds matrix)."""
    node_id, coords, src, dst, metres, seconds = {}, [], [], [], [], []

    def nid(ref, latlon):
        if ref not in node_id:
            node_id[ref] = len(coords)
            coords.append(latlon)
        return node_id[ref]

    for road in roads:
        speed = speeds.get(road.highway)
        if speed is None:
            continue
        ids = [nid(r, c) for r, c in zip(road.refs, road.coords)]
        for (a, b), (p, q) in zip(zip(ids, ids[1:]), zip(road.coords, road.coords[1:])):
            length = h3.great_circle_distance(p, q, unit="m")
            time = length / (speed / 3.6)
            if road.oneway >= 0:
                src.append(a); dst.append(b); metres.append(length); seconds.append(time)
            if road.oneway <= 0:
                src.append(b); dst.append(a); metres.append(length); seconds.append(time)
    n = len(coords)
    if not n:
        raise ValueError("No drivable roads in the extract")
    shape = (n, n)
    # Parallel edges: keep the shortest (coo->csr sums duplicates, so reduce first).
    order = np.lexsort((np.asarray(metres), np.asarray(dst), np.asarray(src)))
    src, dst = np.asarray(src)[order], np.asarray(dst)[order]
    metres, seconds = np.asarray(metres)[order], np.asarray(seconds)[order]
    first = np.ones(len(src), dtype=bool)
    first[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
    src, dst, metres, seconds = src[first], dst[first], metres[first], seconds[first]
    keep = src != dst
    dist = coo_matrix((np.maximum(metres[keep], 0.01), (src[keep], dst[keep])), shape=shape).tocsr()
    time = coo_matrix((np.maximum(seconds[keep], 0.001), (src[keep], dst[keep])), shape=shape).tocsr()
    return np.asarray(coords), dist, time


def cell_matrices(coords, dist, time, cells, detour_fallback=1.3, chunk=48):
    """Shortest-path metres and seconds between cell centres, plus snapping report.

    Cell centres snap to the nearest node of the largest strongly connected
    component. Unreachable pairs fall back to straight line x detour at the
    median network speed.
    """
    _, label = connected_components(dist, directed=True, connection="strong")
    main = np.flatnonzero(label == np.bincount(label).argmax())
    lat0 = float(np.mean(coords[main, 0]))
    xy = np.column_stack(local_xy(coords[main, 0], coords[main, 1], lat0))
    tree = cKDTree(xy)
    centres = np.array([h3.cell_to_latlng(c) for c in cells])
    snap_m, nearest = tree.query(np.column_stack(local_xy(centres[:, 0], centres[:, 1], lat0)))
    nodes = main[nearest]

    C = len(cells)
    metres = np.empty((C, C))
    seconds = np.empty((C, C))
    for start in range(0, C, chunk):
        src = nodes[start:start + chunk]
        metres[start:start + chunk] = dijkstra(dist, directed=True, indices=src)[:, nodes]
        seconds[start:start + chunk] = dijkstra(time, directed=True, indices=src)[:, nodes]

    straight = np.array([[h3.great_circle_distance(a, b, unit="m") for b in centres] for a in centres])
    reachable = np.isfinite(metres) & np.isfinite(seconds)
    off = ~np.eye(C, dtype=bool) & reachable & (straight > 0)
    speed = float(np.median(metres[off] / np.maximum(seconds[off], 1e-9))) if off.any() else 5.0
    metres = np.where(reachable, metres, straight * detour_fallback)
    seconds = np.where(reachable, seconds, straight * detour_fallback / speed)
    np.fill_diagonal(metres, 0)
    np.fill_diagonal(seconds, 0)
    report = {
        "graph_nodes": int(len(coords)), "largest_component_nodes": int(len(main)),
        "snap_distance_m": {"median": float(np.median(snap_m)), "max": float(np.max(snap_m))},
        "unreachable_pairs": int((~reachable).sum()),
        "detour_factor_median": float(np.median(metres[off] / straight[off])) if off.any() else None,
        "van_speed_kmh_median": speed * 3.6,
    }
    return metres, seconds, report
