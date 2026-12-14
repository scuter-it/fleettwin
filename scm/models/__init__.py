"""MobilityBehaviorModel stages consume urban features and time context."""

from typing import Mapping, Protocol, Sequence

Features = Mapping[str, float]


class DemandModel(Protocol):
    def expected_rentals(self, origin: Features, context: Features) -> float: ...


class DestinationModel(Protocol):
    def probabilities(
        self, origin: Features, destinations: Sequence[Features], context: Features
    ) -> Sequence[float]: ...


class TripModel(Protocol):
    def sample_trip(self, origin: Features, destination: Features, seed: int) -> tuple[float, float]:
        """Return distance in meters and duration in seconds."""
        ...


class EnergyModel(Protocol):
    def consumption_wh(self, trip: Features, context: Features) -> float: ...
