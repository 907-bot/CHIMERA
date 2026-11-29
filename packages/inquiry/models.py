"""Scientific Agency, World Model, and Inquiry Lifecycle Data Models (CHIMERA v8.0).

Defines the core ontological and epistemic structures:
  - ScientificConcept: Universal conceptual abstractions (e.g. Negative Feedback, Conservation, Phase Transition)
  - WorldEntity, WorldProperty, WorldProcess, WorldModel: Ontological world representation
  - AnomalyRecord: Classified surprises (STATISTICAL, INSTRUMENT, NUMERICAL, MODEL_INCOMPLETE, MECHANISTIC, DOMAIN_VIOLATION)
  - DiscriminatingExperiment: Information gain-based optimal experiment selection
  - EvidenceState: Strict scientific lifecycle (never jumping from Simulated to Accepted Law)
  - Inquiry: The central scientific inquiry object
"""

from __future__ import annotations
import uuid
import math
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
from pydantic import BaseModel, ConfigDict, Field


class EvidenceState(str, Enum):
    """Strict epistemic state of scientific evidence.
    
    A hypothesis must never jump directly from SIMULATED to ACCEPTED LAW.
    """
    SIMULATED = "SIMULATED"
    NUMERICALLY_VERIFIED = "NUMERICALLY_VERIFIED"
    SYNTHETIC_GENERALIZED = "SYNTHETIC_GENERALIZED"
    EMPIRICALLY_TESTED = "EMPIRICALLY_TESTED"
    EXPERIMENTALLY_SUPPORTED = "EXPERIMENTALLY_SUPPORTED"
    REPLICATED = "REPLICATED"
    REJECTED = "REJECTED"
    INCONCLUSIVE_INSUFFICIENT_EVIDENCE = "INCONCLUSIVE_INSUFFICIENT_EVIDENCE"


class AnomalyClass(str, Enum):
    """Classification of scientific surprise/anomaly."""
    STATISTICAL = "STATISTICAL"           # Rare event or distribution shift
    INSTRUMENT = "INSTRUMENT"             # Calibration, sensor noise, or measurement artifact
    NUMERICAL = "NUMERICAL"               # Solver instability, truncation, or discretization error
    MODEL_INCOMPLETE = "MODEL_INCOMPLETE" # Discrepancy with existing model
    MECHANISTIC = "MECHANISTIC"           # Missing process, unobserved dimension, or latent variable
    DOMAIN_VIOLATION = "DOMAIN_VIOLATION" # Observation violates an assumed regime or boundary


class ScientificConcept(BaseModel):
    """Universal conceptual abstraction linking mathematical models across disciplines."""
    model_config = ConfigDict(frozen=True)

    concept_id: str
    name: str
    domain: str  # "Physics", "Chemistry", "Biology", "Universal"
    description: str
    exemplars: List[str] = Field(default_factory=list)
    mathematical_signatures: List[str] = Field(default_factory=list)


class WorldProperty(BaseModel):
    """A measurable property of a world entity with dimensional units."""
    model_config = ConfigDict(frozen=True)

    name: str
    unit: str  # e.g., "m/s", "N/m", "mol/L", "dimensionless"
    dimension: str  # e.g., "[L][T]^-1", "[M][T]^-2"
    is_observed: bool = True
    latent: bool = False
    typical_range: Tuple[float, float] = (-1000000.0, 1000000.0)



class WorldEntity(BaseModel):
    """An entity existing within the scientific domain."""
    model_config = ConfigDict(frozen=True)

    entity_id: str
    name: str
    category: str  # "particle", "molecule", "organism", "environment", "instrument"
    properties: Dict[str, WorldProperty] = Field(default_factory=dict)


class WorldProcess(BaseModel):
    """A dynamical or causal process transforming world entities."""
    model_config = ConfigDict(frozen=True)

    process_id: str
    name: str
    governing_equation_type: str  # "ODE", "PDE", "Stochastic", "Algebraic", "AgentPolicy"
    active_entities: List[str] = Field(default_factory=list)
    validity_regime: str = "Standard conditions"


class CausalRelation(BaseModel):
    """Directional causal relationship between variables."""
    model_config = ConfigDict(frozen=True)

    cause: str
    effect: str
    mechanism: str
    confidence: float = 1.0


class ScientificWorldModel(BaseModel):
    """Internal ontological representation of the domain."""
    model_config = ConfigDict(frozen=True)

    domain: str
    entities: Dict[str, WorldEntity] = Field(default_factory=dict)
    processes: Dict[str, WorldProcess] = Field(default_factory=dict)
    causal_graph: List[CausalRelation] = Field(default_factory=list)
    known_invariants: List[str] = Field(default_factory=list)
    unknown_variables: List[str] = Field(default_factory=list)


class AnomalyRecord(BaseModel):
    """Structured record of an observed surprise or deviation from expectations."""
    model_config = ConfigDict(frozen=True)

    anomaly_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    domain: str
    anomaly_class: AnomalyClass
    description: str
    observed_deviation: float  # e.g., z-score, relative residual, or p-value
    baseline_expectation: str
    observed_value: str
    mundane_explanations: List[str] = Field(default_factory=list)
    radical_explanations: List[str] = Field(default_factory=list)


class FalsificationCondition(BaseModel):
    """Pre-registered condition required to decisively reject a hypothesis."""
    model_config = ConfigDict(frozen=True)

    prediction_target: str
    expected_value: float
    tolerance: float  # Acceptable deviation
    comparator: str = "within_tolerance"  # "within_tolerance", "strictly_greater", "sign_match"
    action_on_failure: str = "REJECT"


class CandidateHypothesis(BaseModel):
    """A competing candidate model inside an Inquiry."""
    model_config = ConfigDict(frozen=False)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    equation: str
    concept: Optional[ScientificConcept] = None
    parameters: Dict[str, float] = Field(default_factory=dict)
    parameter_uncertainties: Dict[str, float] = Field(default_factory=dict)
    
    # Tri-Metric Evaluation (Never collapsed into one single metric)
    simulator_fit_r2: float = Field(ge=-1.0, le=1.0, default=0.0)
    empirical_score_r2: Optional[float] = None
    scientific_confidence: float = Field(ge=0.0, le=1.0, default=0.1)

    complexity_penalty: float = 0.0
    evidence_state: EvidenceState = EvidenceState.SIMULATED
    
    falsifiers: List[FalsificationCondition] = Field(default_factory=list)
    candidate_library: List[str] = Field(default_factory=list)
    observed_variables: List[str] = Field(default_factory=list)
    hidden_variables: List[str] = Field(default_factory=list)
    provenance_hash: str = ""


class DiscriminatingExperiment(BaseModel):
    """An experiment designed specifically to separate competing hypotheses."""
    model_config = ConfigDict(frozen=True)

    experiment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str
    target_intervention: Dict[str, Any]  # e.g. {"mass": 2.0, "initial_velocity": 5.0}
    predicted_outcomes: Dict[str, float]  # hypothesis_id -> predicted numeric outcome
    
    # Information gain metric: E[V] = InfoGain - Cost - Risk
    expected_information_gain: float = Field(ge=0.0, description="Expected entropy reduction in nats/bits")
    measurement_cost: float = Field(ge=0.0, default=1.0)
    risk_penalty: float = Field(ge=0.0, default=0.0)
    net_experimental_value: float = Field(default=0.0)

    is_feasible: bool = True
    executed: bool = False
    observed_outcome: Optional[float] = None


class Inquiry(BaseModel):
    """The central scientific inquiry object in CHIMERA.
    
    Tracks the full lifecycle of a question:
    world -> anomaly -> question -> world model -> competing hypotheses
    -> discriminating experiment -> surprise/evidence -> belief revision -> next question.
    """
    model_config = ConfigDict(frozen=False)

    inquiry_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    question: str
    domain: str
    motivation_anomaly: Optional[AnomalyRecord] = None
    
    world_model: ScientificWorldModel
    competing_hypotheses: List[CandidateHypothesis] = Field(default_factory=list)
    proposed_experiments: List[DiscriminatingExperiment] = Field(default_factory=list)
    
    # Bayesian posterior belief distribution across competing hypotheses
    belief_distribution: Dict[str, float] = Field(default_factory=dict)
    
    status: EvidenceState = EvidenceState.SIMULATED
    insufficient_evidence_reason: Optional[str] = None
    
    unresolved_contradictions: List[str] = Field(default_factory=list)
    next_best_question: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

    def update_beliefs(self, experiment_id: str, measured_value: float, noise_sigma: float = 0.05) -> None:
        """Update Bayesian probability distribution over hypotheses given experimental outcome."""
        exp = next((e for e in self.proposed_experiments if e.experiment_id == experiment_id), None)
        if not exp:
            return

        prior = self.belief_distribution or {h.id: 1.0 / max(len(self.competing_hypotheses), 1) for h in self.competing_hypotheses}
        likelihoods = {}
        for h in self.competing_hypotheses:
            pred = exp.predicted_outcomes.get(h.id, 0.0)
            # Gaussian likelihood P(y | H)
            diff = measured_value - pred
            likelihood = (1.0 / (math.sqrt(2 * math.pi) * noise_sigma)) * math.exp(-0.5 * (diff / noise_sigma) ** 2)
            likelihoods[h.id] = max(likelihood, 1e-12)

        # Posterior = Prior * Likelihood / Normalization
        unnorm_post = {h_id: prior.get(h_id, 1.0) * likelihoods.get(h_id, 1e-12) for h_id in prior}
        total = sum(unnorm_post.values())
        if total > 0:
            self.belief_distribution = {h_id: prob / total for h_id, prob in unnorm_post.items()}
        
        self.updated_at = datetime.utcnow().isoformat()
