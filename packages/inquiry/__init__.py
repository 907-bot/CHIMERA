"""CHIMERA Scientific Agency & Inquiry Module (v8.0)."""

from packages.inquiry.models import (
    EvidenceState,
    AnomalyClass,
    ScientificConcept,
    WorldProperty,
    WorldEntity,
    WorldProcess,
    CausalRelation,
    ScientificWorldModel,
    AnomalyRecord,
    FalsificationCondition,
    CandidateHypothesis,
    DiscriminatingExperiment,
    Inquiry,
)
from packages.inquiry.concepts import UNIVERSAL_CONCEPTS
from packages.inquiry.engine import InquiryEngine

__all__ = [
    "EvidenceState",
    "AnomalyClass",
    "ScientificConcept",
    "WorldProperty",
    "WorldEntity",
    "WorldProcess",
    "CausalRelation",
    "ScientificWorldModel",
    "AnomalyRecord",
    "FalsificationCondition",
    "CandidateHypothesis",
    "DiscriminatingExperiment",
    "Inquiry",
    "UNIVERSAL_CONCEPTS",
    "InquiryEngine",
]
