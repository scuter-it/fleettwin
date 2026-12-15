"""Provenance labels shared by pipeline stages."""

from enum import StrEnum


class DataOrigin(StrEnum):
    OBSERVED = "observed"
    LEARNED_SYNTHETIC = "learned_synthetic"
    RULE_BASED = "rule_based"
    ASSUMED = "assumed"
