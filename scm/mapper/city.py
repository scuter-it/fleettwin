"""Generate urban features over a seeded, independent H3 layout."""

from dataclasses import dataclass

import h3
import numpy as np

from scm.profiler.osm import FUNCTIONS


@dataclass(frozen=True)
class CityLayout:
    center: tuple[float, float]
    rings: int = 8
    resolution: int = 8
    centers: int = 3
    density_scale: float = 1.0

    def build_city(self, seed: int) -> dict[str, dict[str, float]]:
        anchor = h3.latlng_to_cell(*self.center, self.resolution)
        cells = sorted(h3.grid_disk(anchor, self.rings))
        coords = [h3.cell_to_latlng(cell) for cell in cells]
        if not 1 <= self.centers <= len(cells) or self.density_scale <= 0:
            raise ValueError("Invalid synthetic city parameters")
        rng = np.random.default_rng(seed)
        others = [i for i, cell in enumerate(cells) if cell != anchor]
        sites = [cells.index(anchor), *rng.choice(others, self.centers - 1, replace=False)]
        radii = np.array([
            [h3.great_circle_distance(coord, coords[i], unit="km") for i in sites]
            for coord in coords
        ])
        # Objects per square km. Each zone has a separate attractor scale.
        base = np.array([3.0, 0.3, 1.0, 0.3, 0.05, 0.6, 0.4])
        peak = rng.uniform(0.3, 1.5, (len(sites), len(FUNCTIONS))) * [10, 18, 34, 15, 8, 8, 20]
        width = rng.uniform(0.9, 3.0, (len(sites), len(FUNCTIONS)))
        values = (base + (np.exp(-radii[:, :, None] / width) * peak).sum(axis=1)) * self.density_scale
        density = dict(zip(cells, values))
        result = {}
        for i, cell in enumerate(cells):
            neighbors = sorted(set(h3.grid_disk(cell, 1)) - {cell})
            nearby = [density[n] for n in neighbors if n in density]
            neighborhood = np.mean(nearby, axis=0) if nearby else values[i]
            row = dict(zip(FUNCTIONS, map(float, values[i])))
            row.update({f"neighbor_{k}": float(x) for k, x in zip(FUNCTIONS, neighborhood)})
            row["centrality"] = float(radii[i, 0])
            row["density"] = float(values[i].sum())
            row["accessibility"] = row["transit"] + row["neighbor_transit"]
            result[cell] = row
        return result


def pair_distances(cells: list[str]) -> np.ndarray:
    coords = [h3.cell_to_latlng(cell) for cell in cells]
    lat, lon = np.radians(np.asarray(coords)).T
    dlat = lat[:, None] - lat
    dlon = lon[:, None] - lon
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin(dlon / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
