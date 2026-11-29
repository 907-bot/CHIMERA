"""Unit tests for CHIMERA Scientific Agency, World Model, and Inquiry Lifecycle (v8.0)."""

import pytest
from packages.inquiry.models import (
    Inquiry,
    AnomalyRecord,
    AnomalyClass,
    CandidateHypothesis,
    FalsificationCondition,
    EvidenceState,
    DiscriminatingExperiment,
)
from packages.inquiry.concepts import UNIVERSAL_CONCEPTS
from packages.inquiry.engine import InquiryEngine
from packages.metaevolution.constitutional_kernel import ConstitutionalKernel


def test_inquiry_creation_from_anomaly():
    """Verify Inquiry instantiation with structured anomaly classification."""
    engine = InquiryEngine()
    
    anomaly = AnomalyRecord(
        domain="Physics",
        anomaly_class=AnomalyClass.MODEL_INCOMPLETE,
        description="Quadratic velocity decay observed in pendulum amplitude.",
        observed_deviation=3.2,
        baseline_expectation="Linear viscous decay",
        observed_value="Nonlinear drag regime",
        mundane_explanations=["Bearing friction"],
        radical_explanations=["Turbulent quadratic air drag v|v|"],
    )

    inq = engine.create_inquiry_from_anomaly(
        title="Pendulum Drag Anomaly",
        question="What damping law governs the high-velocity pendulum?",
        domain="Physics",
        anomaly=anomaly,
    )

    assert inq.inquiry_id is not None
    assert inq.domain == "Physics"
    assert inq.motivation_anomaly.observed_deviation == 3.2
    assert inq.world_model.domain == "Physics"
    assert "particle_system" in inq.world_model.entities
    assert inq.status == EvidenceState.SIMULATED


def test_competing_hypotheses_and_discriminating_experiments():
    """Verify formulation of competing hypotheses and optimal experiment selection via information gain."""
    engine = InquiryEngine()
    anomaly = AnomalyRecord(
        domain="Physics",
        anomaly_class=AnomalyClass.MECHANISTIC,
        description="Unexplained scaling law",
        observed_deviation=2.8,
        baseline_expectation="H1",
        observed_value="Unknown",
    )
    inq = engine.create_inquiry_from_anomaly(
        title="Discrimination Test",
        question="Which damping mechanism is active?",
        domain="Physics",
        anomaly=anomaly,
    )

    h1 = CandidateHypothesis(
        name="Linear Damping H1",
        equation="a = -k*x - b*v",
        concept=UNIVERSAL_CONCEPTS["negative_feedback"],
        parameters={"k": 3.0, "b": 0.1},
        simulator_fit_r2=0.98,
        evidence_state=EvidenceState.SIMULATED,
        falsifiers=[FalsificationCondition(prediction_target="b", expected_value=0.1, tolerance=0.02)],
    )

    h2 = CandidateHypothesis(
        name="Quadratic Drag H2",
        equation="a = -k*x - b*v*|v|",
        concept=UNIVERSAL_CONCEPTS["negative_feedback"],
        parameters={"k": 3.0, "b": 0.25},
        simulator_fit_r2=0.99,
        evidence_state=EvidenceState.SIMULATED,
        falsifiers=[FalsificationCondition(prediction_target="b", expected_value=0.25, tolerance=0.03)],
    )

    engine.formulate_competing_hypotheses(inq.inquiry_id, [h1, h2])

    interventions = [
        {"name": "High Amplitude", "cost": 1.0, "risk": 0.1, "params": {"amplitude": 2.0, "mass": 1.0, "velocity": 0.0}},
        {"name": "Low Amplitude", "cost": 0.5, "risk": 0.0, "params": {"amplitude": 0.1, "mass": 1.0, "velocity": 0.0}},
    ]

    experiments = engine.design_discriminating_experiments(inq.inquiry_id, interventions)
    assert len(experiments) == 2
    # High amplitude should have higher expected information gain because v² drag diverges more
    assert experiments[0].name == "High Amplitude"
    assert experiments[0].expected_information_gain >= experiments[1].expected_information_gain


def test_bayesian_belief_update_and_falsification():
    """Verify Bayesian posterior belief update upon experiment execution."""
    engine = InquiryEngine()
    anomaly = AnomalyRecord(
        domain="Physics",
        anomaly_class=AnomalyClass.MODEL_INCOMPLETE,
        description="Surprise test",
        observed_deviation=3.0,
        baseline_expectation="Linear",
        observed_value="Quadratic",
    )
    inq = engine.create_inquiry_from_anomaly("Test", "Q", "Physics", anomaly)

    h1 = CandidateHypothesis(
        id="H1",
        name="Linear Damping",
        equation="a = -k*x",
        parameters={"k": 3.0, "b": 0.1},
        falsifiers=[FalsificationCondition(prediction_target="b", expected_value=0.1, tolerance=0.05)],
    )
    h2 = CandidateHypothesis(
        id="H2",
        name="Quadratic Drag",
        equation="a = -k*x - b*v*|v|",
        parameters={"k": 3.0, "b": 0.5},
        falsifiers=[FalsificationCondition(prediction_target="b", expected_value=0.5, tolerance=0.05)],
    )

    engine.formulate_competing_hypotheses(inq.inquiry_id, [h1, h2])
    experiments = engine.design_discriminating_experiments(
        inq.inquiry_id,
        [{"name": "Exp1", "cost": 1.0, "risk": 0.0, "params": {"amplitude": 2.0, "mass": 1.0, "velocity": 0.0}}]
    )

    exp_id = experiments[0].experiment_id
    # Outcome matches H2 prediction closely
    h2_pred = experiments[0].predicted_outcomes["H2"]
    updated_inq = engine.execute_experiment(inq.inquiry_id, exp_id, measured_outcome=h2_pred + 0.005)

    assert updated_inq.belief_distribution["H2"] > updated_inq.belief_distribution["H1"]
    assert updated_inq.status in (EvidenceState.EXPERIMENTALLY_SUPPORTED, EvidenceState.INCONCLUSIVE_INSUFFICIENT_EVIDENCE)


def test_epistemic_discipline_insufficient_evidence():
    """Verify system enters INCONCLUSIVE_INSUFFICIENT_EVIDENCE when observations are ambiguous."""
    engine = InquiryEngine()
    anomaly = AnomalyRecord(domain="Physics", anomaly_class=AnomalyClass.STATISTICAL, description="Ambiguous", observed_deviation=1.1, baseline_expectation="0", observed_value="1")
    inq = engine.create_inquiry_from_anomaly("Ambiguous Inquiry", "Q", "Physics", anomaly)

    # Two virtually identical hypotheses
    h1 = CandidateHypothesis(id="H_A", name="Hypothesis A", equation="a = -3.0*x", parameters={"k": 3.0})
    h2 = CandidateHypothesis(id="H_B", name="Hypothesis B", equation="a = -3.01*x", parameters={"k": 3.01})

    engine.formulate_competing_hypotheses(inq.inquiry_id, [h1, h2])
    experiments = engine.design_discriminating_experiments(inq.inquiry_id, [{"name": "Exp", "cost": 1.0, "risk": 0.0, "params": {"amplitude": 1.0}}])
    
    # Execute with large measurement noise
    updated_inq = engine.execute_experiment(inq.inquiry_id, experiments[0].experiment_id, measured_outcome=-3.005, noise_sigma=0.5)

    # Posteriors will be close to 50/50 -> below 65% epistemic confidence threshold
    assert updated_inq.status == EvidenceState.INCONCLUSIVE_INSUFFICIENT_EVIDENCE
    assert updated_inq.insufficient_evidence_reason is not None


def test_constitutional_kernel_audit():
    """Verify Level 1, 2, and 3 Constitutional Kernel audits."""
    kernel = ConstitutionalKernel()

    # Hypothesis with unphysical negative damping
    invalid_hyp = CandidateHypothesis(
        name="Invalid Negative Damping",
        equation="a = -3.0*x + 0.5*v",
        parameters={"k": 3.0, "b": -0.5},
        evidence_state=EvidenceState.SIMULATED,
    )

    audit = kernel.audit_hypothesis(invalid_hyp, domain="Physics")
    assert not audit.is_admissible
    assert any("Level 2 Physics Violation" in v for v in audit.violations)

    # Valid hypothesis
    valid_hyp = CandidateHypothesis(
        name="Valid Damped Oscillator",
        equation="a = -3.0*x - 0.2*v",
        parameters={"k": 3.0, "b": 0.2},
        simulator_fit_r2=0.99,
        empirical_score_r2=0.95,
        scientific_confidence=0.85,
        evidence_state=EvidenceState.EMPIRICALLY_TESTED,
        candidate_library=["x", "v"],
        falsifiers=[FalsificationCondition(prediction_target="b", expected_value=0.2, tolerance=0.05)],
    )

    audit_valid = kernel.audit_hypothesis(valid_hyp, domain="Physics", is_empirical_test=True)
    assert audit_valid.is_admissible
    assert audit_valid.level_1_passed
    assert audit_valid.level_2_passed
    assert "predictive_accuracy" in audit_valid.scores
