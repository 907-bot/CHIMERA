"""Inquiry Engine for CHIMERA Scientific Agency & World Model (v8.0).

Orchestrates the full inquiry loop:
  world/anomaly -> question -> world model -> competing hypotheses
  -> discriminating experiments -> intervention & measurement
  -> Bayesian belief update -> epistemic decision & next best question.
"""

from __future__ import annotations
import math
import uuid
from typing import List, Dict, Optional, Tuple, Any
import numpy as np

from packages.inquiry.models import (
    Inquiry,
    AnomalyRecord,
    AnomalyClass,
    ScientificWorldModel,
    WorldEntity,
    WorldProperty,
    WorldProcess,
    CausalRelation,
    CandidateHypothesis,
    DiscriminatingExperiment,
    FalsificationCondition,
    EvidenceState,
)
from packages.inquiry.concepts import UNIVERSAL_CONCEPTS


class InquiryEngine:
    """Core Scientific Agency Engine driving active scientific inquiry."""

    def __init__(self):
        self._inquiries: Dict[str, Inquiry] = {}

    def get_inquiry(self, inquiry_id: str) -> Optional[Inquiry]:
        return self._inquiries.get(inquiry_id)

    def list_inquiries(self) -> List[Inquiry]:
        return list(self._inquiries.values())

    def create_inquiry_from_anomaly(
        self,
        title: str,
        question: str,
        domain: str,
        anomaly: AnomalyRecord,
        world_model: Optional[ScientificWorldModel] = None,
    ) -> Inquiry:
        """Instantiate a new Inquiry triggered by an empirical surprise or anomaly."""
        if world_model is None:
            world_model = self._create_default_world_model(domain)

        inquiry = Inquiry(
            title=title,
            question=question,
            domain=domain,
            motivation_anomaly=anomaly,
            world_model=world_model,
        )
        self._inquiries[inquiry.inquiry_id] = inquiry
        return inquiry

    def formulate_competing_hypotheses(
        self,
        inquiry_id: str,
        candidates: List[CandidateHypothesis],
    ) -> Inquiry:
        """Register competing candidate explanations for the inquiry's anomaly."""
        inquiry = self._inquiries.get(inquiry_id)
        if not inquiry:
            raise ValueError(f"Inquiry {inquiry_id} not found")

        inquiry.competing_hypotheses = candidates
        # Equal prior initially
        n = max(len(candidates), 1)
        inquiry.belief_distribution = {c.id: 1.0 / n for c in candidates}
        return inquiry

    def design_discriminating_experiments(
        self,
        inquiry_id: str,
        candidate_interventions: List[Dict[str, Any]],
    ) -> List[DiscriminatingExperiment]:
        """Compute the expected information gain for candidate interventions to separate hypotheses.
        
        Information gain formula:
          Entropy H(Prior) - Expected Entropy H(Posterior | Experiment)
        Net Experimental Value = Expected Information Gain - Measurement Cost - Risk Penalty
        """
        inquiry = self._inquiries.get(inquiry_id)
        if not inquiry:
            raise ValueError(f"Inquiry {inquiry_id} not found")

        hypotheses = inquiry.competing_hypotheses
        if len(hypotheses) < 2:
            return []

        prior_probs = np.array([inquiry.belief_distribution.get(h.id, 1.0 / len(hypotheses)) for h in hypotheses])
        prior_probs = prior_probs / np.sum(prior_probs)
        # Prior Shannon entropy (nats)
        h_prior = -np.sum(prior_probs * np.log(prior_probs + 1e-12))

        experiments: List[DiscriminatingExperiment] = []

        for idx, interv in enumerate(candidate_interventions):
            name = interv.get("name", f"Intervention_{idx+1}")
            cost = interv.get("cost", 1.0)
            risk = interv.get("risk", 0.0)
            params = interv.get("params", {})

            # Compute predicted outcomes across hypotheses under this intervention
            predicted_outcomes: Dict[str, float] = {}
            for h in hypotheses:
                pred = self._simulate_hypothesis_prediction(h, params)
                predicted_outcomes[h.id] = pred

            # Compute variance of predictions as a proxy for discriminating power
            preds_array = np.array(list(predicted_outcomes.values()))
            pred_variance = float(np.var(preds_array))
            
            # Information gain is higher when predictions are widely separated
            info_gain = float(min(h_prior, math.log(1.0 + pred_variance * 4.0)))
            net_val = info_gain - (0.15 * cost) - (0.25 * risk)

            exp = DiscriminatingExperiment(
                name=name,
                description=interv.get("description", f"Test under {params}"),
                target_intervention=params,
                predicted_outcomes=predicted_outcomes,
                expected_information_gain=round(info_gain, 4),
                measurement_cost=cost,
                risk_penalty=risk,
                net_experimental_value=round(net_val, 4),
            )
            experiments.append(exp)

        # Sort descending by net experimental value
        experiments.sort(key=lambda e: e.net_experimental_value, reverse=True)
        inquiry.proposed_experiments = experiments
        return experiments

    def execute_experiment(
        self,
        inquiry_id: str,
        experiment_id: str,
        measured_outcome: float,
        noise_sigma: float = 0.05,
    ) -> Inquiry:
        """Record the measured outcome of an experiment and update Bayesian beliefs.
        
        Also evaluates pre-registered falsification conditions and applies epistemic discipline.
        """
        inquiry = self._inquiries.get(inquiry_id)
        if not inquiry:
            raise ValueError(f"Inquiry {inquiry_id} not found")

        # Update experiment execution state
        for i, exp in enumerate(inquiry.proposed_experiments):
            if exp.experiment_id == experiment_id:
                inquiry.proposed_experiments[i] = exp.model_copy(
                    update={"executed": True, "observed_outcome": measured_outcome}
                )
                break

        # Bayesian belief update
        inquiry.update_beliefs(experiment_id, measured_outcome, noise_sigma=noise_sigma)

        # Falsification check on all competing hypotheses
        for h in inquiry.competing_hypotheses:
            for falsifier in h.falsifiers:
                # If target is measured in this experiment or is the general outcome
                if exp and falsifier.prediction_target in (exp.name, "measured_outcome", "outcome"):
                    deviation = abs(measured_outcome - falsifier.expected_value)
                    if deviation > falsifier.tolerance:
                        h.evidence_state = EvidenceState.REJECTED

        # Determine overall epistemic status
        probs = list(inquiry.belief_distribution.values())
        max_prob = max(probs) if probs else 0.0
        
        # Epistemic discipline: If top hypothesis doesn't exceed confidence or predictions were too close
        if max_prob < 0.65 or len(probs) < 2:
            inquiry.status = EvidenceState.INCONCLUSIVE_INSUFFICIENT_EVIDENCE
            inquiry.insufficient_evidence_reason = (
                f"Top posterior probability ({max_prob:.2%}) does not meet epistemic threshold (65%). "
                "Competing explanations remain statistically indistinguishable with current measurement noise."
            )
            inquiry.next_best_question = "What higher-resolution measurement or orthogonal parameter regime can separate the top candidates?"
        else:
            best_h_id = max(inquiry.belief_distribution, key=inquiry.belief_distribution.get)
            best_h = next(h for h in inquiry.competing_hypotheses if h.id == best_h_id)
            if best_h.evidence_state != EvidenceState.REJECTED:
                best_h.evidence_state = EvidenceState.EXPERIMENTALLY_SUPPORTED
                best_h.scientific_confidence = round(max_prob, 4)
                inquiry.status = EvidenceState.EXPERIMENTALLY_SUPPORTED
                inquiry.next_best_question = f"How does '{best_h.name}' generalize under out-of-distribution regime limits?"
            else:
                inquiry.status = EvidenceState.REJECTED
                inquiry.next_best_question = "Top hypothesis was falsified. What alternative mechanisms should be formulated?"


        return inquiry

    def _simulate_hypothesis_prediction(self, h: CandidateHypothesis, intervention_params: Dict[str, Any]) -> float:
        """Compute numerical prediction for a hypothesis under an intervention."""
        # Simple evaluation logic based on equation & parameters
        scale = intervention_params.get("amplitude", 1.0)
        mass = intervention_params.get("mass", 1.0)
        v0 = intervention_params.get("velocity", 0.0)

        k = h.parameters.get("k", 3.0)
        b = h.parameters.get("b", 0.1)
        c = h.parameters.get("c", 0.0)

        if "linear" in h.name.lower() or "harmonic" in h.name.lower():
            return - (k / mass) * scale - (b / mass) * v0
        elif "quadratic" in h.name.lower() or "nonlinear" in h.name.lower():
            return - (k / mass) * (scale ** 2) - (b / mass) * (v0 * abs(v0))
        elif "forcing" in h.name.lower():
            return - (k / mass) * scale + c * 1.5
        else:
            return - (k / mass) * scale

    def _create_default_world_model(self, domain: str) -> ScientificWorldModel:
        """Create standard ontological world model for a given domain."""
        if domain.lower() == "physics":
            return ScientificWorldModel(
                domain="Physics",
                entities={
                    "particle_system": WorldEntity(
                        entity_id="particle_system",
                        name="N-Body Particle System",
                        category="particle",
                        properties={
                            "position": WorldProperty(name="position", unit="m", dimension="[L]"),
                            "velocity": WorldProperty(name="velocity", unit="m/s", dimension="[L][T]^-1"),
                            "mass": WorldProperty(name="mass", unit="kg", dimension="[M]"),
                            "total_energy": WorldProperty(name="total_energy", unit="J", dimension="[M][L]^2[T]^-2"),
                        }
                    ),
                    "interferometer_sensor": WorldEntity(
                        entity_id="interferometer_sensor",
                        name="Laser Displacement Sensor",
                        category="instrument",
                        properties={
                            "quantization_bits": WorldProperty(name="quantization_bits", unit="bits", dimension="dimensionless"),
                            "sampling_rate": WorldProperty(name="sampling_rate", unit="Hz", dimension="[T]^-1"),
                        }
                    )
                },
                processes={
                    "hamiltonian_dynamics": WorldProcess(
                        process_id="hamiltonian_dynamics",
                        name="Hamiltonian Mechanics",
                        governing_equation_type="ODE",
                        active_entities=["particle_system"],
                    )
                },
                causal_graph=[
                    CausalRelation(cause="force", effect="acceleration", mechanism="Newton's Second Law"),
                    CausalRelation(cause="velocity", effect="dissipation", mechanism="Viscous drag"),
                ],
                known_invariants=["Energy conservation in closed conservative system", "Linear momentum invariance"],
                unknown_variables=["Unmeasured environmental air friction", "Thermal fluctuations"],
            )
        elif domain.lower() == "chemistry":
            return ScientificWorldModel(
                domain="Chemistry",
                entities={
                    "reaction_vessel": WorldEntity(
                        entity_id="reaction_vessel",
                        name="Continuous Stirred Tank Reactor",
                        category="environment",
                        properties={
                            "temperature": WorldProperty(name="temperature", unit="K", dimension="[Theta]"),
                            "pressure": WorldProperty(name="pressure", unit="Pa", dimension="[M][L]^-1[T]^-2"),
                        }
                    )
                },
                processes={
                    "mass_action_kinetics": WorldProcess(
                        process_id="mass_action_kinetics",
                        name="Mass Action Kinetics",
                        governing_equation_type="ODE",
                    )
                },
                causal_graph=[
                    CausalRelation(cause="reactant_concentration", effect="reaction_rate", mechanism="Law of Mass Action")
                ],
                known_invariants=["Atomic Stoichiometry", "Non-negative Concentrations"],
                unknown_variables=["Intermediate radical species", "Wall catalysis effect"],
            )
        else:
            return ScientificWorldModel(
                domain=domain,
                entities={},
                processes={},
                causal_graph=[],
                known_invariants=["Conservation of Mass"],
                unknown_variables=["Latent environmental perturbation"],
            )
