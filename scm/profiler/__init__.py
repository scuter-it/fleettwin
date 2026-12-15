"""UrbanProfiler contracts for cell-level urban features."""

from typing import Mapping, Protocol


class UrbanProfiler(Protocol):
    def profile(self, cell_ids: list[str]) -> Mapping[str, Mapping[str, float]]:
        """Return functional, accessibility and neighborhood features by cell."""
        ...
