"""FleetTwin World adapter boundary for precomputed model outputs."""

from typing import Any, Literal, Protocol

WorldMode = Literal["parametric", "learned"]


class FleetTwinWorldAdapter(Protocol):
    def build_world(self, mode: WorldMode, seed: int) -> Any:
        """Return a World consumed by both FleetTwin simulation engines."""
        ...
