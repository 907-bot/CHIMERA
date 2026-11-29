"""Constitutional Scientific Evolution Kernel for CHIMERA (v8.0).

Enforces the three-level governance hierarchy:
  - Level 1: Immutable Scientific Constitution (non-negotiable safety, provenance, falsification)
  - Level 2: Domain Rules (Physics conservation, Chemistry stoichiometry, Biology resource budgets)
  - Level 3: Evolutionary Preferences & Multi-Objective Pareto Frontier
"""

from __future__ import annotations
import math
from typing import List, Dict, Tuple, Any, Optional
from pydantic import BaseModel, ConfigDict, Field
from packages.inquiry.models import CandidateHypothesis, EvidenceState


class ConstitutionalAuditResult(BaseModel):
    """Structured report of compliance with the Scientific Constitution."""
    model_config = ConfigDict(frozen=True)

    is_admissible: bool
    level_1_passed: bool
    level_2_passed: bool
    violations: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    pareto_rank: int = 1
    scores: Dict[str, float] = Field(default_factory=dict)


class ConstitutionalKernel:
    """Scientific Constitution & Multi-Objective Pareto Selection Engine."""

    def audit_hypothesis(
        self,
        hypothesis: CandidateHypothesis,
        domain: str = "Physics",
        is_empirical_test: bool = False,
    ) -> ConstitutionalAuditResult:
        """Audit a candidate hypothesis against Level 1, 2, and 3 scientific rules."""
        violations: List[str] = []
        warnings: List[str] = []

        # -------------------------------------------------------------
        # LEVEL 1: Non-Negotiable Scientific Rules (Immutable Kernel)
        # -------------------------------------------------------------

        # 1. No acceptance based solely on training-set fit without held-out validation
        if hypothesis.evidence_state == EvidenceState.EXPERIMENTALLY_SUPPORTED and hypothesis.empirical_score_r2 is None:
            if not is_empirical_test:
                violations.append("Level 1 Violation: Cannot claim EXPERIMENTALLY_SUPPORTED without independent empirical test.")

        # 2. Every candidate promoted beyond raw CANDIDATE must have explicit falsifiers
        if hypothesis.evidence_state not in (EvidenceState.SIMULATED, EvidenceState.REJECTED):
            if not hypothesis.falsifiers:
                violations.append("Level 1 Violation: Hypothesis lacks pre-registered falsification conditions.")

        # 3. Provenance and audit metadata required
        if not hypothesis.candidate_library:
            warnings.append("Candidate search vocabulary was not published in hypothesis metadata.")

        # -------------------------------------------------------------
        # LEVEL 2: Domain Rules
        # -------------------------------------------------------------
        if domain.lower() == "physics":
            # Energy/Damping must have non-negative dissipation parameter
            b_val = hypothesis.parameters.get("b", 0.0)
            if b_val < -1e-6:
                violations.append("Level 2 Physics Violation: Damping coefficient 'b' is negative (violates 2nd law of thermodynamics / passive dissipation).")
        
        elif domain.lower() == "chemistry":
            # Concentration parameters must be non-negative
            for param_name, val in hypothesis.parameters.items():
                if val < 0.0:
                    violations.append(f"Level 2 Chemistry Violation: Rate/concentration parameter '{param_name}' cannot be negative.")

        elif domain.lower() == "biology":
            carrying_capacity = hypothesis.parameters.get("K", 100.0)
            if carrying_capacity <= 0.0:
                violations.append("Level 2 Biology Violation: Environmental carrying capacity 'K' must be strictly positive.")

        # -------------------------------------------------------------
        # LEVEL 3: Evolutionary Preferences & Scoring
        # -------------------------------------------------------------
        sim_acc = max(0.0, hypothesis.simulator_fit_r2)
        emp_acc = hypothesis.empirical_score_r2 if hypothesis.empirical_score_r2 is not None else 0.0
        
        # Simplicity metric (fewer terms / parameters = higher score)
        param_count = len(hypothesis.parameters)
        simplicity = 1.0 / (1.0 + 0.2 * param_count + 0.1 * len(hypothesis.equation))
        
        # Robustness / Confidence
        confidence = hypothesis.scientific_confidence

        scores = {
            "predictive_accuracy": round(0.5 * sim_acc + 0.5 * emp_acc, 4),
            "simplicity": round(simplicity, 4),
            "confidence": round(confidence, 4),
        }

        level_1_pass = len([v for v in violations if "Level 1" in v]) == 0
        level_2_pass = len([v for v in violations if "Level 2" in v]) == 0
        is_admissible = level_1_pass and level_2_pass

        return ConstitutionalAuditResult(
            is_admissible=is_admissible,
            level_1_passed=level_1_pass,
            level_2_passed=level_2_pass,
            violations=violations,
            warnings=warnings,
            scores=scores,
        )

    def compute_pareto_frontier(
        self,
        hypotheses: List[CandidateHypothesis],
    ) -> List[Tuple[CandidateHypothesis, int]]:
        """Rank hypotheses across multi-objective Pareto frontier:
          Objective 1: Predictive accuracy (Sim + Emp R²)
          Objective 2: Simplicity (parsimony)
          Objective 3: Scientific confidence
        
        Returns list of (hypothesis, pareto_rank) where rank 1 is non-dominated front.
        """
        if not hypotheses:
            return []

        # Extract objective vectors
        points = []
        for h in hypotheses:
            acc = 0.5 * (h.simulator_fit_r2) + 0.5 * (h.empirical_score_r2 or 0.0)
            simplicity = 1.0 / (1.0 + 0.1 * len(h.equation))
            conf = h.scientific_confidence
            points.append((acc, simplicity, conf))

        n = len(hypotheses)
        ranks = [1] * n

        # Non-dominated sorting
        for i in range(n):
            for j in range(n):
                if i != j:
                    # j dominates i if j is >= in all and strictly > in at least one
                    j_dominates_i = (
                        points[j][0] >= points[i][0] and
                        points[j][1] >= points[i][1] and
                        points[j][2] >= points[i][2] and
                        (points[j][0] > points[i][0] or points[j][1] > points[i][1] or points[j][2] > points[i][2])
                    )
                    if j_dominates_i:
                        ranks[i] += 1

        return list(zip(hypotheses, ranks))
