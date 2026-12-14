"""SyntheticCityMapper contract for a configurable virtual urban layout."""

from typing import Mapping, Protocol


class SyntheticCityMapper(Protocol):
    def build_city(self, seed: int) -> Mapping[str, Mapping[str, float]]:
        """Return synthetic H3 cells and their urban features."""
        ...
