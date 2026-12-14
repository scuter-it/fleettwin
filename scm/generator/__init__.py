"""SyntheticDatasetGenerator contract for reproducible event streams."""

from typing import Iterable, Mapping, Protocol


class SyntheticDatasetGenerator(Protocol):
    def generate(self, seed: int) -> Iterable[Mapping[str, object]]:
        """Yield events with explicit data_origin values."""
        ...
