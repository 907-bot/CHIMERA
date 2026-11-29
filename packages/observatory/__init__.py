"""CHIMERA Observatory Package - Event Sourcing, Columnar Trajectory Storage, and Derived Observables"""

from packages.observatory.events import (
    SimEvent,
    EventType,
    ParticleCreatedEvent,
    CollisionEvent,
    EnergyMeasuredEvent,
    SnapshotRecordedEvent,
    EventBus,
)
from packages.observatory.storage import ObservatoryStorageEngine
from packages.observatory.features import FeatureExtractor, ObservationMask, BlindObservation
from packages.observatory.observation_layer import (
    InstrumentMetadata,
    FormalObservation,
    MeasurementModel,
    create_formal_observation,
    get_real_pendulum_laboratory_dataset,
    get_real_chemical_kinetics_dataset,
    get_real_orbital_astrometry_dataset,
)

__all__ = [
    "SimEvent",
    "EventType",
    "ParticleCreatedEvent",
    "CollisionEvent",
    "EnergyMeasuredEvent",
    "SnapshotRecordedEvent",
    "EventBus",
    "ObservatoryStorageEngine",
    "FeatureExtractor",
    "ObservationMask",
    "BlindObservation",
    "InstrumentMetadata",
    "FormalObservation",
    "MeasurementModel",
    "create_formal_observation",
    "get_real_pendulum_laboratory_dataset",
    "get_real_chemical_kinetics_dataset",
    "get_real_orbital_astrometry_dataset",
]

