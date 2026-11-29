import os
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple, Union
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from packages.core.models import WorldConfig
from packages.physics.engine import DeterministicEngine
from packages.observatory.events import (
    SimEvent,
    EventType,
    SnapshotRecordedEvent,
    EnergyMeasuredEvent,
)
from packages.observatory.storage import ObservatoryStorageEngine
from packages.observatory.features import FeatureExtractor, ObservationMask, BlindObservation
from packages.physics.energy import EnergyMetrics
from packages.symbolic.benchmark_worlds import generate_blind_data, ALL_BENCHMARKS
from packages.symbolic.discovery_engine import DiscoveryEngine
from packages.symbolic.registry import HypothesisRegistry
from packages.agents.debate_engine import DebateEngine
from packages.agents.hypothesis_graph import HypothesisGraph
from packages.multiverse.models import (
    WorldFamilyType,
    WorldFamilySpec,
    WorldBranchSpec,
    MultiverseBatchResult,
    LyapunovResult,
    InvariantResult,
)
from packages.multiverse.orchestrator import MultiverseOrchestrator
from packages.chemistry.models import (
    ChemicalSpecies,
    Reaction,
    ReactionNetwork,
    ChemistryState,
    AutocatalyticCycleResult,
    KineticsSimulationResult,
)
from packages.chemistry.kinetics import MassActionKineticsSolver, BENCHMARK_NETWORKS
from packages.chemistry.detector import AutocatalysisDetector
from packages.chemistry.agent import ChemistAgent
from packages.alife.models import Environment, ALifeSimulationResult
from packages.alife.evolution import EvolutionaryEngine
from packages.alife.agent import BiologistAgent
from packages.intelligence.models import (
    NeuralPolicy,
    SensoryObservation,
    SocialSimulationResult,
)
from packages.intelligence.controller import NeuralAgentController
from packages.intelligence.information import EmergenceDetector
from packages.intelligence.agent import SocialScientistAgent
from packages.civilization.models import CivilizationSimulationResult
from packages.civilization.civilization import ScientificCivilizationEngine
from packages.civilization.agent import CivilizationArchivistAgent
from packages.cosmology.models import CelestialBody, CosmologicalWorldConfig
from packages.cosmology.nbody_cosmology import NBodyCosmologyEngine
from packages.inquiry.models import (
    Inquiry,
    AnomalyRecord,
    AnomalyClass,
    CandidateHypothesis,
    DiscriminatingExperiment,
    FalsificationCondition,
    EvidenceState,
)
from packages.inquiry.concepts import UNIVERSAL_CONCEPTS
from packages.inquiry.engine import InquiryEngine
from packages.observatory.observation_layer import (
    InstrumentMetadata,
    MeasurementModel,
    FormalObservation,
    get_real_pendulum_laboratory_dataset,
    get_real_chemical_kinetics_dataset,
    get_real_orbital_astrometry_dataset,
)
from packages.metaevolution.constitutional_kernel import ConstitutionalKernel, ConstitutionalAuditResult

app = FastAPI(
    title="CHIMERA Scientific Observatory Gateway",
    description="Event-Sourced Universal Telemetry & Trajectory API Gateway",
    version="1.0",
)


# Global service instances with durable file-backed persistence
storage_path = os.getenv("CHIMERA_STORAGE_PATH", "data/observatory.duckdb")
registry_path = os.getenv("CHIMERA_REGISTRY_PATH", "data/registry.db")
if storage_path != ":memory:":
    os.makedirs(os.path.dirname(storage_path), exist_ok=True)
if registry_path != ":memory:":
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)

storage = ObservatoryStorageEngine(storage_path)
hypothesis_registry = HypothesisRegistry(registry_path)
discovery_engine = DiscoveryEngine(registry=hypothesis_registry)
hypothesis_graph = HypothesisGraph()
debate_engine = DebateEngine(graph=hypothesis_graph)
multiverse_orchestrator = MultiverseOrchestrator()
chemist_agent = ChemistAgent()
biologist_agent = BiologistAgent()
social_scientist_agent = SocialScientistAgent()
civilization_archivist = CivilizationArchivistAgent()
inquiry_engine = InquiryEngine()
constitutional_kernel = ConstitutionalKernel()


def _seed_canonical_inquiries():
    """Seed initial benchmark scientific inquiries."""
    anomaly = AnomalyRecord(
        domain="Physics",
        anomaly_class=AnomalyClass.MODEL_INCOMPLETE,
        description="Physical pendulum oscillation decay exhibits 3.4σ deviation from linear viscous model at high angular velocity (θ > 0.4 rad).",
        observed_deviation=3.4,
        baseline_expectation="Exponential envelope decay e^(-γ*t) with constant damping ratio",
        observed_value="Non-exponential quadratic amplitude decay rate with Duffing frequency shift",
        mundane_explanations=[
            "Instrument optical encoder quantization / digital aliasing",
            "Thermal expansion of pendulum pivot bearing",
        ],
        radical_explanations=[
            "Nonlinear aerodynamic drag regime with quadratic velocity dependence (v|v|)",
            "Coupled parametric resonance with laboratory mounting structure",
        ]
    )

    inq = inquiry_engine.create_inquiry_from_anomaly(
        title="Nonlinear Damping & Aerodynamic Drag Transition",
        question="What dynamical mechanism governs the decaying oscillation of the physical pendulum under anomalous high-velocity damping?",
        domain="Physics",
        anomaly=anomaly,
    )

    h1 = CandidateHypothesis(
        name="Linear Viscous Restitution (H1)",
        equation="a = -k*x - b*v",
        concept=UNIVERSAL_CONCEPTS["negative_feedback"],
        parameters={"k": 9.87, "b": 0.05},
        simulator_fit_r2=0.982,
        empirical_score_r2=0.814,
        scientific_confidence=0.35,
        evidence_state=EvidenceState.SIMULATED,
        candidate_library=["x", "v"],
        observed_variables=["x", "v"],
        falsifiers=[
            FalsificationCondition(
                prediction_target="b",
                expected_value=0.05,
                tolerance=0.01,
            )
        ]
    )

    h2 = CandidateHypothesis(
        name="Quadratic Turbulent Aerodynamic Drag (H2)",
        equation="a = -k*x - b*v*|v|",
        concept=UNIVERSAL_CONCEPTS["negative_feedback"],
        parameters={"k": 9.87, "b": 0.12},
        simulator_fit_r2=0.998,
        empirical_score_r2=0.976,
        scientific_confidence=0.88,
        evidence_state=EvidenceState.EMPIRICALLY_TESTED,
        candidate_library=["x", "v", "v*|v|"],
        observed_variables=["x", "v"],
        falsifiers=[
            FalsificationCondition(
                prediction_target="b",
                expected_value=0.12,
                tolerance=0.02,
            )
        ]
    )

    h3 = CandidateHypothesis(
        name="Hidden Harmonic Base Excitation (H3)",
        equation="a = -k*x + F_0*cos(omega*t)",
        concept=UNIVERSAL_CONCEPTS["conservation_symmetry"],
        parameters={"k": 9.87, "F_0": 0.08, "omega": 3.14},
        simulator_fit_r2=0.941,
        empirical_score_r2=0.620,
        scientific_confidence=0.15,
        evidence_state=EvidenceState.REJECTED,
        candidate_library=["x", "cos(omega*t)"],
        observed_variables=["x", "t"],
        hidden_variables=["F_0"],
        falsifiers=[
            FalsificationCondition(
                prediction_target="F_0",
                expected_value=0.08,
                tolerance=0.01,
            )
        ]
    )

    inquiry_engine.formulate_competing_hypotheses(inq.inquiry_id, [h1, h2, h3])

    candidate_interventions = [
        {
            "name": "High-Amplitude Initial Displacement (θ0 = 1.2 rad)",
            "description": "Excite deep turbulent regime where v² drag diverges maximally from linear drag.",
            "cost": 1.0,
            "risk": 0.1,
            "params": {"amplitude": 1.2, "mass": 1.0, "velocity": 0.0},
        },
        {
            "name": "Heavy Inertial Bob (Mass = 3.0 kg)",
            "description": "Suppress air drag acceleration relative to gravitational restoring force.",
            "cost": 1.5,
            "risk": 0.2,
            "params": {"amplitude": 0.5, "mass": 3.0, "velocity": 0.0},
        },
        {
            "name": "Vacuum Chamber Evacuation (P = 0.01 atm)",
            "description": "Decisively eliminate atmospheric fluid resistance to test base excitation.",
            "cost": 4.0,
            "risk": 0.5,
            "params": {"amplitude": 0.5, "mass": 1.0, "velocity": 0.0},
        },
    ]

    inquiry_engine.design_discriminating_experiments(inq.inquiry_id, candidate_interventions)


_seed_canonical_inquiries()



class SimRunRequest(BaseModel):
    world_id: str = "world_001"
    seed: int = 42
    steps: int = 500
    num_particles: int = 10
    dt: float = 0.01
    integrator_type: str = "verlet"


class SimRunResponse(BaseModel):
    world_id: str
    steps_recorded: int
    initial_hash: str
    final_hash: str
    status: str


# Mount Web Dashboard Static Assets
web_dir = Path(__file__).parent.parent / "web"
if web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")


@app.get("/")
@app.get("/dashboard")
def serve_dashboard():
    """Serve the interactive CHIMERA Scientific Observatory Web Dashboard."""
    index_file = web_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "CHIMERA Scientific Observatory Gateway v1.0", "docs": "/docs"}


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "1.0", "service": "chimera-observatory-api"}


@app.post("/api/v1/sim/run", response_model=SimRunResponse)
def run_simulation(req: SimRunRequest):
    """Execute a deterministic simulation run and auto-record to Observatory."""
    config = WorldConfig(
        world_id=req.world_id,
        seed=req.seed,
        num_particles=req.num_particles,
        dt=req.dt,
        integrator_type=req.integrator_type,
    )
    engine = DeterministicEngine(config=config)
    history = engine.run(req.steps)

    # Store trajectory into DuckDB columnar storage
    storage.store_trajectory(history)

    # Emit & store milestone events
    for state in [history[0], history[-1]]:
        energy = EnergyMetrics.compute_all(state.particles)
        ev_energy = EnergyMeasuredEvent(
            world_id=state.world_id,
            step=state.step,
            time=state.time,
            payload=energy,
        )
        storage.store_event(ev_energy)

        ev_snap = SnapshotRecordedEvent(
            world_id=state.world_id,
            step=state.step,
            time=state.time,
            payload={"particle_count": len(state.particles)},
        )
        storage.store_event(ev_snap)

    from packages.core.serialization import hash_world_state
    init_hash = hash_world_state(history[0])
    final_hash = hash_world_state(history[-1])

    return SimRunResponse(
        world_id=req.world_id,
        steps_recorded=len(history),
        initial_hash=init_hash,
        final_hash=final_hash,
        status="RECORDED",
    )


@app.get("/api/v1/observatory/trajectory/{world_id}")
def get_trajectory(
    world_id: str,
    start_step: int = Query(0, ge=0),
    end_step: Optional[int] = Query(None, ge=0),
):
    """Query trajectory frame slices from DuckDB columnar storage."""
    states = storage.query_trajectory_slice(world_id, start_step=start_step, end_step=end_step)
    if not states:
        raise HTTPException(status_code=404, detail=f"No trajectory records found for world {world_id}")

    return {
        "world_id": world_id,
        "count": len(states),
        "states": [
            {
                "step": s.step,
                "time": s.time,
                "particles": [
                    {
                        "id": p.id,
                        "pos": [p.position.x, p.position.y],
                        "vel": [p.velocity.x, p.velocity.y],
                    }
                    for p in s.particles
                ],
            }
            for s in states
        ],
    }


@app.get("/api/v1/observatory/events/{world_id}")
def get_events(
    world_id: str,
    event_type: Optional[str] = None,
    start_step: int = Query(0, ge=0),
    end_step: Optional[int] = Query(None, ge=0),
):
    """Query logged simulation events from Observatory stream."""
    events = storage.query_events(world_id, event_type=event_type, start_step=start_step, end_step=end_step)
    return {
        "world_id": world_id,
        "count": len(events),
        "events": [
            {
                "event_id": ev.event_id,
                "step": ev.step,
                "time": ev.time,
                "type": ev.event_type,
                "payload": ev.payload,
            }
            for ev in events
        ],
    }


@app.get("/api/v1/observatory/features/{world_id}")
def get_derived_features(world_id: str):
    """Extract derived spatial entropy, energy, and MSD observables for a world trajectory."""
    states = storage.query_trajectory_slice(world_id)
    if not states:
        raise HTTPException(status_code=404, detail=f"No trajectory found for world {world_id}")

    entropy_series = [
        {"step": s.step, "time": s.time, "entropy": FeatureExtractor.spatial_entropy(s.particles)}
        for s in states
    ]

    msd_series = FeatureExtractor.mean_squared_displacement(states, particle_id=1)

    return {
        "world_id": world_id,
        "total_steps": len(states),
        "entropy_series": entropy_series,
        "msd_series": [{"time": t, "msd": val} for t, val in msd_series],
    }


@app.get("/api/v1/observatory/blind/{world_id}")
def get_blind_observation(world_id: str, step: int = Query(0, ge=0)):
    """Retrieve sanitized BlindObservation for AI Scientists (withholding hidden constants)."""
    states = storage.query_trajectory_slice(world_id, start_step=step, end_step=step)
    if not states:
        raise HTTPException(status_code=404, detail=f"No state snapshot found at step {step} for world {world_id}")

    blind_obs = ObservationMask.mask_state(states[0])
    return blind_obs.model_dump()


# ---------------------------------------------------------------------------
# Phase 3: Symbolic Discovery Routes (CHIMERA v0.2b)
# ---------------------------------------------------------------------------

@app.get("/api/v1/benchmark/list")
def list_benchmarks():
    """List all available hidden-law benchmark worlds."""
    return {
        "benchmarks": [
            {"name": name, "description": f"Hidden-law benchmark: {name}"}
            for name in ALL_BENCHMARKS
        ]
    }


@app.post("/api/v1/benchmark/run/{world_name}")
def run_benchmark_world(world_name: str):
    """Run a hidden-law benchmark world and return blind observable data only.

    The response contains ONLY position, velocity, and time arrays.
    Hidden physics parameters (k, GM, b) are NEVER included in the response.
    """
    if world_name not in ALL_BENCHMARKS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown benchmark world '{world_name}'. Available: {list(ALL_BENCHMARKS.keys())}"
        )

    blind_data = generate_blind_data(world_name)

    # Strip numpy arrays to lists for JSON serialisation
    serialisable = {
        "world_name": blind_data["world_name"],
        "num_steps": int(len(blind_data["t"])),
        "t": blind_data["t"].tolist(),
        "x": blind_data["x"].tolist(),
        "v": blind_data["v"].tolist(),
    }
    if "a" in blind_data:
        serialisable["a"] = blind_data["a"].tolist()
    if "y" in blind_data:
        serialisable["y"] = blind_data["y"].tolist()
        serialisable["vx"] = blind_data["vx"].tolist()
        serialisable["vy"] = blind_data["vy"].tolist()

    return serialisable


@app.post("/api/v1/symbolic/discover/{world_name}")
def discover_hidden_law(world_name: str):
    """Trigger the SINDy blind discovery pipeline for a benchmark world.

    Laws are derived mathematically from trajectory data — nothing is hardcoded.
    Returns the best discovered hypothesis with R², RMSE, and candidate equation.
    """
    if world_name not in ALL_BENCHMARKS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown benchmark world '{world_name}'."
        )

    result = discovery_engine.run_discovery(world_name)
    best = result.best_hypothesis

    return {
        "world_name": world_name,
        "elapsed_seconds": round(result.elapsed_seconds, 4),
        "hypotheses_count": len(result.hypotheses),
        "best_hypothesis": {
            "id": best.id,
            "solver": best.solver,
            "candidate_equation": best.candidate_equation,
            "status": best.status,
            "r_squared": best.metrics.r_squared if best.metrics else None,
            "rmse": best.metrics.rmse if best.metrics else None,
            "parameters": best.parameters.values,
        } if best else None,
    }


@app.get("/api/v1/symbolic/hypotheses/{world_name}")
def list_hypotheses(world_name: str, status: Optional[str] = None):
    """List all hypotheses registered for a world (including falsified — immutable)."""
    hyps = hypothesis_registry.get_by_world(world_name, status_filter=status)
    return {
        "world_name": world_name,
        "count": len(hyps),
        "hypotheses": [
            {
                "id": h.id,
                "solver": h.solver,
                "candidate_equation": h.candidate_equation,
                "status": h.status,
                "r_squared": h.metrics.r_squared if h.metrics else None,
                "created_at": h.created_at,
            }
            for h in hyps
        ],
    }


# ---------------------------------------------------------------------------
# Phase 4: Adversarial Scientific Society Routes (CHIMERA v0.3)
# ---------------------------------------------------------------------------

class ConductDebateRequest(BaseModel):
    candidate_equation: Optional[str] = "a = -k*x - b*v*|v|"
    world_id: Optional[str] = "harmonic_spring"
    parameters: Optional[Dict[str, float]] = None
    max_rounds: Optional[int] = 3


@app.post("/api/v1/debate/conduct")
def conduct_debate(req: Optional[ConductDebateRequest] = None):
    """Conduct debate on a specified or benchmark hypothesis."""
    world = req.world_id if req and req.world_id in ALL_BENCHMARKS else "harmonic_spring"
    return run_full_debate(world)


@app.post("/api/v1/debate/{world_name}")
def run_full_debate(world_name: str):
    """Run full adversarial debate pipeline on the best discovered hypothesis.

    Pipeline: Discover (SINDy) → Bull → Bear → Skeptic → Intervention → Arbiter.
    Returns the complete DebateRecord with all arguments and the final verdict.
    """
    if world_name not in ALL_BENCHMARKS:
        raise HTTPException(status_code=404, detail=f"Unknown world '{world_name}'")

    # Step 1: Discover hypothesis via SINDy
    disc_result = discovery_engine.run_discovery(world_name)
    if not disc_result.best_hypothesis:
        raise HTTPException(status_code=500, detail="Discovery produced no hypothesis")

    hyp = disc_result.best_hypothesis

    # Step 2: Run full adversarial debate
    record = debate_engine.debate(hyp)

    return {
        "world_name": world_name,
        "hypothesis": {
            "id": hyp.id,
            "equation": hyp.candidate_equation,
            "r_squared": hyp.metrics.r_squared if hyp.metrics else None,
        },
        "bull": {
            "confidence": record.bull_argument.confidence_score,
            "strongest_claim": record.bull_argument.strongest_claim,
        },
        "bear": {
            "doubt": record.bear_argument.doubt_score,
            "critical_flaw": record.bear_argument.critical_flaw,
        },
        "experiment": {
            "name": record.skeptic_experiment.experiment_name,
            "r_squared_on_perturbed": record.experiment_result.r_squared_on_perturbed,
            "survived": record.experiment_result.survived,
            "interpretation": record.experiment_result.interpretation,
        },
        "verdict": {
            "decision": record.arbiter_verdict.verdict,
            "confidence": record.arbiter_verdict.bayesian_confidence,
            "reasoning": record.arbiter_verdict.reasoning,
        },
        "final_status": record.final_status,
        "duration_seconds": record.duration_seconds,
    }


@app.get("/api/v1/debate/graph/summary")
def get_graph_summary():
    """Return node counts for the hypothesis provenance graph."""
    return {
        "node_counts": hypothesis_graph.summary(),
        "accepted": hypothesis_graph.accepted_hypotheses(),
        "rejected": hypothesis_graph.rejected_hypotheses(),
    }


@app.get("/api/v1/debate/graph/lineage/{hypothesis_id}")
def get_hypothesis_lineage(hypothesis_id: str):
    """Return the full provenance DAG for a specific hypothesis."""
    lineage = hypothesis_graph.get_hypothesis_lineage(hypothesis_id)
    return lineage


# ---------------------------------------------------------------------------
# Phase 5: Multiverse & Cross-World Discovery Routes (CHIMERA v0.4)
# ---------------------------------------------------------------------------

class RunWorldFamilyRequest(BaseModel):
    family_id: Optional[str] = None
    family_type: Union[WorldFamilyType, str] = WorldFamilyType.FAMILY_A_INITIAL_CONDITIONS
    base_config: Optional[WorldConfig] = None
    num_worlds: int = Field(default=10, ge=1)
    steps_per_world: Optional[int] = None
    steps: Optional[int] = None
    parameter_sweep_key: Optional[str] = None
    parameter_sweep_values: Optional[List[float]] = None
    chaos_perturbation_epsilon: float = 1e-8


@app.post("/api/v1/multiverse/run-family")
def run_world_family(req: Union[WorldFamilySpec, RunWorldFamilyRequest]):
    """Execute a parallel World Family (Family A, B, C, or D) and detect invariants/chaos."""
    try:
        if isinstance(req, WorldFamilySpec):
            spec = req
        else:
            fam_str = str(req.family_type).lower()
            if "family_b" in fam_str or "chaos" in fam_str or "lyapunov" in fam_str:
                fam_type = WorldFamilyType.FAMILY_B_CHAOS_LYAPUNOV
            elif "family_c" in fam_str or "param" in fam_str or "sweep" in fam_str:
                fam_type = WorldFamilyType.FAMILY_C_PARAMETER_SWEEP
            elif "family_d" in fam_str or "branch" in fam_str:
                fam_type = WorldFamilyType.FAMILY_D_BRANCHING_CHECKPOINT
            else:
                fam_type = WorldFamilyType.FAMILY_A_INITIAL_CONDITIONS

            steps = req.steps_per_world or req.steps or 50
            spec = WorldFamilySpec(
                family_id=req.family_id or f"fam_{uuid.uuid4().hex[:8]}",
                family_type=fam_type,
                base_config=req.base_config or WorldConfig(),
                num_worlds=req.num_worlds,
                steps_per_world=steps,
                parameter_sweep_key=req.parameter_sweep_key,
                parameter_sweep_values=req.parameter_sweep_values,
                chaos_perturbation_epsilon=req.chaos_perturbation_epsilon,
            )
        result = multiverse_orchestrator.run_family(spec)
        return result.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/v1/multiverse/chaos-analysis")
def analyze_chaos(config: Optional[WorldConfig] = None, steps: int = 150, epsilon: float = 1e-8):
    """Run Lyapunov trajectory divergence analysis on a base world configuration."""
    cfg = config or WorldConfig()
    lyap_result = multiverse_orchestrator.chaos_calculator.calculate_lyapunov(
        base_config=cfg,
        steps=steps,
        epsilon=epsilon,
    )
    return lyap_result.model_dump()


class BranchTimelineRequest(BaseModel):
    base_config: WorldConfig = Field(default_factory=WorldConfig)
    total_steps: int = 100
    branch_specs: List[WorldBranchSpec] = Field(default_factory=list)


@app.post("/api/v1/multiverse/branch")
def branch_checkpoint_timeline(
    req: BranchTimelineRequest,
):
    """Branch multiple child timelines from a parent checkpoint at step k."""
    if not req.branch_specs:
        raise HTTPException(status_code=400, detail="Must provide at least one WorldBranchSpec.")

    timelines = multiverse_orchestrator.run_family_d(
        base_config=req.base_config,
        total_steps=req.total_steps,
        branch_specs=req.branch_specs,
    )

    # Persist all branched child trajectories and branch events into DuckDB
    for w_id, traj in timelines.items():
        if traj:
            storage.store_trajectory(traj)
            storage.store_event(SimEvent(
                event_id=f"branch_ev_{uuid.uuid4().hex[:8]}",
                world_id=w_id,
                step=traj[0].step,
                time=traj[0].time,
                event_type=EventType.TIMELINE_BRANCHED,
                payload={
                    "parent_world_id": req.base_config.world_id,
                    "child_world_id": w_id,
                    "total_steps": len(traj),
                }
            ))

    summary = {
        w_id: {
            "total_steps": len(traj),
            "final_particle_count": len(traj[-1].particles) if traj else 0,
        }
        for w_id, traj in timelines.items()
    }
    return {"parent_world_id": req.base_config.world_id, "timelines": summary}


# ---------------------------------------------------------------------------
# Phase 6: Reaction-Network Chemistry Routes (CHIMERA v0.6)
# ---------------------------------------------------------------------------

@app.get("/api/v1/chemistry/networks/benchmark/{network_name}")
def get_benchmark_network(network_name: str):
    """Retrieve canonical benchmark reaction network definition (brusselator, formose, lotka_volterra)."""
    if network_name not in BENCHMARK_NETWORKS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown benchmark network '{network_name}'. Available: {list(BENCHMARK_NETWORKS.keys())}"
        )
    net = BENCHMARK_NETWORKS[network_name]()
    return net.model_dump()


class ChemistrySimulateRequest(BaseModel):
    network_name: Optional[str] = "brusselator"
    network: Optional[ReactionNetwork] = None
    total_time: float = 40.0
    dt: float = 0.01
    steps: Optional[int] = None


@app.post("/api/v1/chemistry/simulate")
def simulate_reaction_network(req: Optional[ChemistrySimulateRequest] = None):
    """Run deterministic mass-action kinetics simulation on a reaction network."""
    r = req or ChemistrySimulateRequest()
    if r.network:
        net = r.network
    else:
        name = r.network_name if r.network_name and r.network_name in BENCHMARK_NETWORKS else "brusselator"
        net = BENCHMARK_NETWORKS[name]()

    total_time = r.total_time
    if r.steps and r.steps > 0:
        total_time = r.steps * r.dt

    solver = MassActionKineticsSolver(net)
    sim_result = solver.simulate(total_time=total_time, dt=r.dt)

    detector = AutocatalysisDetector(net)
    analysis = detector.analyze_trajectory(sim_result)

    return {
        "network_name": net.name,
        "species": net.get_species_names(),
        "species_names": net.get_species_names(),
        "time_points_count": len(sim_result.time_points),
        "final_concentrations": {
            sp: sim_result.concentrations[sp][-1]
            for sp in net.get_species_names()
        },
        "concentrations_history": {
            sp: sim_result.concentrations[sp]
            for sp in net.get_species_names()
        },
        "autocatalysis_analysis": analysis.model_dump(),
    }


@app.post("/api/v1/chemistry/analyze-stoichiometry")
def analyze_stoichiometry(network: ReactionNetwork):
    """Perform formal stoichiometric and pathway audit via ChemistAgent."""
    report = chemist_agent.analyze_network(network)
    return report.model_dump()


# ---------------------------------------------------------------------------
# Phase 7: Artificial Life & Evolutionary Dynamics Routes (CHIMERA v0.7-0.8)
# ---------------------------------------------------------------------------

@app.post("/api/v1/alife/simulate")
def simulate_artificial_life(
    initial_population: int = 15,
    total_steps: int = 80,
    seed: int = 42,
    speciation_threshold: float = 0.25,
):
    """Run an artificial life evolutionary simulation with speciation and metabolism."""
    engine = EvolutionaryEngine(seed=seed, speciation_threshold=speciation_threshold)
    sim_result = engine.run_simulation(initial_population_size=initial_population, total_steps=total_steps)
    report = biologist_agent.analyze_simulation(sim_result)

    return {
        "simulation_id": sim_result.simulation_id,
        "total_steps": sim_result.total_steps,
        "total_births": sim_result.total_births,
        "total_deaths": sim_result.total_deaths,
        "final_population": sim_result.final_population_size,
        "species_count": len(sim_result.phylogenetic_tree_nodes),
        "biologist_report": report.model_dump(),
    }


# ---------------------------------------------------------------------------
# Phase 8: Embodied Intelligence & Emergence Routes (CHIMERA v0.9)
# ---------------------------------------------------------------------------

@app.post("/api/v1/intelligence/evaluate-emergence")
def evaluate_collective_emergence(
    num_agents: int = 10,
    steps: int = 50,
):
    """Evaluate information-theoretic collective emergence (Transfer Entropy & Swarm Polarization)."""
    detector = EmergenceDetector()

    # Generate representative swarming test trajectory
    vel_history = []
    sig_history = [[float(np.sin(t * 0.1))] for t in range(steps)]

    for t in range(steps):
        heading = np.sin(t * 0.08)
        step_vels = [
            (float(np.cos(heading + i * 0.02)), float(np.sin(heading + i * 0.02)))
            for i in range(num_agents)
        ]
        vel_history.append(step_vels)

    # 2 signals for transfer entropy
    sig_0 = [float(np.sin(t * 0.1)) for t in range(steps)]
    sig_1 = [float(np.sin(t * 0.1 - 0.05)) for t in range(steps)]

    metrics = detector.evaluate_swarm_trajectory(vel_history, [sig_0, sig_1])

    sim_res = SocialSimulationResult(
        total_steps=steps,
        num_agents=num_agents,
        information_metrics=metrics,
        mean_energy_history=[30.0] * steps,
        polarization_history=[metrics.swarm_polarization] * steps,
    )

    report = social_scientist_agent.analyze_social_dynamics(sim_res)
    return report.model_dump()


# ---------------------------------------------------------------------------
# Phase 9: Scientific Civilization Routes (CHIMERA v1.0)
# ---------------------------------------------------------------------------

@app.post("/api/v1/civilization/simulate")
def simulate_civilization(
    generations: int = Query(default=10, ge=1, le=100),
    num_observers: int = Query(default=5, ge=2, le=20),
    ground_truth_k: float = Query(default=3.0),
):
    """Simulate an in-world scientific civilization over multiple generations."""
    engine = ScientificCivilizationEngine(num_observers=num_observers)
    result = engine.run_civilization(generations=generations, ground_truth_k=ground_truth_k)
    return result.model_dump()


# ---------------------------------------------------------------------------
# Phase 13: 3D Symplectic Cosmological N-Body Routes (CHIMERA v5.0)
# ---------------------------------------------------------------------------

class SimulateCosmologyRequest(BaseModel):
    steps: int = Field(default=300, ge=10, le=2000)
    dt: float = Field(default=0.015, gt=0.0)
    g_grav: float = Field(default=1.0, gt=0.0)
    softening: float = Field(default=0.05, ge=0.0)
    bodies: Optional[List[CelestialBody]] = None


@app.post("/api/v1/cosmology/simulate-trajectory")
def simulate_cosmology_trajectory(req: Optional[SimulateCosmologyRequest] = None):
    """Run genuine 3D Symplectic N-Body simulation and return full 3D coordinates for WebGL."""
    r = req or SimulateCosmologyRequest()
    if not r.bodies:
        r.bodies = [
            CelestialBody(id="star", name="Sol Prime", mass=1200.0, radius=2.2, position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0)),
            CelestialBody(id="planet_1", name="Hermes", mass=0.8, radius=0.6, position=(8.0, 0.0, 0.0), velocity=(0.0, 12.24, 0.0)),
            CelestialBody(id="planet_2", name="Terra Nova", mass=2.5, radius=0.9, position=(16.0, 0.0, 0.0), velocity=(0.0, 8.66, 0.8)),
            CelestialBody(id="planet_3", name="Ares Giant", mass=8.0, radius=1.3, position=(26.0, 0.0, 1.5), velocity=(0.0, 6.79, -0.6)),
        ]

    cfg = CosmologicalWorldConfig(
        world_id="sol_system_3d",
        g_grav=r.g_grav,
        softening=r.softening,
        dt=r.dt,
        bodies=r.bodies,
    )
    engine = NBodyCosmologyEngine(cfg)

    current_bodies = r.bodies
    trajectory = []

    for step in range(r.steps):
        body_snapshots = [
            {
                "id": b.id,
                "name": b.name,
                "mass": b.mass,
                "radius": b.radius,
                "position": [round(b.position[0], 4), round(b.position[1], 4), round(b.position[2], 4)],
                "velocity": [round(b.velocity[0], 4), round(b.velocity[1], 4), round(b.velocity[2], 4)],
            }
            for b in current_bodies
        ]

        pos = np.array([b.position for b in current_bodies])
        vel = np.array([b.velocity for b in current_bodies])
        masses = np.array([b.mass for b in current_bodies])
        ke = 0.5 * np.sum(masses * np.sum(vel**2, axis=-1))

        pe = 0.0
        n = len(current_bodies)
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(pos[i] - pos[j]) + r.softening
                pe -= r.g_grav * masses[i] * masses[j] / dist

        trajectory.append({
            "step": step,
            "time": round(step * r.dt, 4),
            "bodies": body_snapshots,
            "kinetic_energy": round(float(ke), 4),
            "potential_energy": round(float(pe), 4),
            "total_energy": round(float(ke + pe), 4),
        })
        current_bodies = engine.step(current_bodies)

    e_init = trajectory[0]["total_energy"]
    e_final = trajectory[-1]["total_energy"]
    drift_pct = round(abs(e_final - e_init) / max(abs(e_init), 1e-6) * 100, 6)

    # Persist genuine 3D cosmology trajectory and recording event into DuckDB
    storage.store_cosmology_trajectory(cfg.world_id, r.dt, trajectory)
    storage.store_event(SimEvent(
        event_id=f"cosmo_ev_{uuid.uuid4().hex[:8]}",
        world_id=cfg.world_id,
        step=r.steps,
        time=round(r.steps * r.dt, 4),
        event_type=EventType.COSMOLOGY_TRAJECTORY_RECORDED,
        payload={
            "total_steps": r.steps,
            "dt": r.dt,
            "energy_drift_pct": drift_pct,
            "body_count": len(r.bodies),
        }
    ))

    return {
        "world_id": cfg.world_id,
        "total_steps": r.steps,
        "dt": r.dt,
        "initial_energy": e_init,
        "final_energy": e_final,
        "energy_drift_pct": drift_pct,
        "trajectory": trajectory,
    }


@app.get("/api/v1/cosmology/trajectory/{world_id}")
def get_cosmology_trajectory(
    world_id: str,
    start_step: int = Query(0, ge=0),
    end_step: Optional[int] = Query(None, ge=0),
):
    """Query 3D cosmological N-body trajectory frames from DuckDB."""
    frames = storage.query_cosmology_trajectory(world_id, start_step=start_step, end_step=end_step)
    if not frames:
        raise HTTPException(status_code=404, detail=f"No 3D trajectory records found for world {world_id}")
    return {
        "world_id": world_id,
        "count": len(frames),
        "trajectory": frames,
    }


# ---------------------------------------------------------------------------
# Scientific Agency, Inquiry Lifecycle & Reality-Check Routes (CHIMERA v8.0)
# ---------------------------------------------------------------------------

class CreateInquiryRequest(BaseModel):
    title: str
    question: str
    domain: str = "Physics"
    anomaly_class: str = "MODEL_INCOMPLETE"
    anomaly_description: str
    observed_deviation: float = 3.0
    baseline_expectation: str = "Linear / standard model prediction"
    observed_value: str = "Anomalous nonlinear observation"
    mundane_explanations: List[str] = Field(default_factory=list)
    radical_explanations: List[str] = Field(default_factory=list)


class RunExperimentRequest(BaseModel):
    experiment_id: str
    measured_outcome: float
    noise_sigma: float = 0.05


class MeasureRequest(BaseModel):
    t: List[float]
    x_true: List[float]
    instrument_id: str = "LAB-ROT-ENC-04"
    sensor_type: str = "Optical Interferometer"
    noise_sigma: float = 0.02
    quantization_bits: Optional[int] = 14
    bias_offset: float = 0.0
    calibration_uncertainty: float = 0.005


@app.get("/api/v1/inquiry/list")
def list_inquiries():
    """List all active and archived scientific inquiries with epistemic state."""
    inquiries = inquiry_engine.list_inquiries()
    return [inq.model_dump() for inq in inquiries]


@app.get("/api/v1/inquiry/concepts")
def get_universal_concepts():
    """Retrieve the library of universal scientific conceptual abstractions."""
    return {k: c.model_dump() for k, c in UNIVERSAL_CONCEPTS.items()}


@app.get("/api/v1/inquiry/{inquiry_id}")
def get_inquiry_detail(inquiry_id: str):
    """Retrieve full details for a scientific inquiry including world model and competing hypotheses."""
    inquiry = inquiry_engine.get_inquiry(inquiry_id)
    if not inquiry:
        raise HTTPException(status_code=404, detail=f"Inquiry {inquiry_id} not found")
    return inquiry.model_dump()


@app.post("/api/v1/inquiry/create")
def create_inquiry(req: CreateInquiryRequest):
    """Instantiate a new scientific inquiry from an observed anomaly."""
    try:
        ac = AnomalyClass(req.anomaly_class)
    except ValueError:
        ac = AnomalyClass.MODEL_INCOMPLETE

    anomaly = AnomalyRecord(
        domain=req.domain,
        anomaly_class=ac,
        description=req.anomaly_description,
        observed_deviation=req.observed_deviation,
        baseline_expectation=req.baseline_expectation,
        observed_value=req.observed_value,
        mundane_explanations=req.mundane_explanations or ["Instrument sensor noise", "Boundary disturbance"],
        radical_explanations=req.radical_explanations or ["Novel physical mechanism / non-linear regime"],
    )

    inquiry = inquiry_engine.create_inquiry_from_anomaly(
        title=req.title,
        question=req.question,
        domain=req.domain,
        anomaly=anomaly,
    )
    return inquiry.model_dump()


@app.post("/api/v1/inquiry/{inquiry_id}/discriminate")
def generate_discriminating_experiments(
    inquiry_id: str,
    candidate_interventions: Optional[List[Dict[str, Any]]] = None,
):
    """Compute optimal discriminating experiments maximizing expected information gain."""
    inquiry = inquiry_engine.get_inquiry(inquiry_id)
    if not inquiry:
        raise HTTPException(status_code=404, detail=f"Inquiry {inquiry_id} not found")

    interventions = candidate_interventions or [
        {
            "name": "High-Amplitude Perturbation",
            "description": "Probe regime where nonlinear damping dominates restoring force.",
            "cost": 1.0,
            "risk": 0.1,
            "params": {"amplitude": 1.5, "mass": 1.0, "velocity": 0.0},
        },
        {
            "name": "Heavy Inertial Load",
            "description": "Vary mass by factor of 3 to decouple drag from gravitational restitution.",
            "cost": 1.5,
            "risk": 0.2,
            "params": {"amplitude": 0.5, "mass": 3.0, "velocity": 0.0},
        },
        {
            "name": "Extreme Velocity Injection",
            "description": "High kinetic energy initial impulse to evaluate asymptotic drag limit.",
            "cost": 2.5,
            "risk": 0.4,
            "params": {"amplitude": 0.2, "mass": 1.0, "velocity": 4.0},
        },
    ]

    experiments = inquiry_engine.design_discriminating_experiments(inquiry_id, interventions)
    return [e.model_dump() for e in experiments]


@app.post("/api/v1/inquiry/{inquiry_id}/run-experiment")
def execute_inquiry_experiment(inquiry_id: str, req: RunExperimentRequest):
    """Execute an experiment intervention, perform Bayesian belief update, and apply epistemic discipline."""
    try:
        updated_inquiry = inquiry_engine.execute_experiment(
            inquiry_id=inquiry_id,
            experiment_id=req.experiment_id,
            measured_outcome=req.measured_outcome,
            noise_sigma=req.noise_sigma,
        )
        return updated_inquiry.model_dump()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/observatory/observations/real")
def get_real_world_observations():
    """Retrieve authoritative real-world empirical datasets for reality checks."""
    pendulum = get_real_pendulum_laboratory_dataset()
    chemistry = get_real_chemical_kinetics_dataset()
    astronomy = get_real_orbital_astrometry_dataset()

    return {
        "datasets": [
            pendulum.model_dump(),
            chemistry.model_dump(),
            astronomy.model_dump(),
        ]
    }


@app.post("/api/v1/observatory/measure")
def apply_measurement_model(req: MeasureRequest):
    """Simulate instrument transfer function: y_measured = h(x_true, theta) + epsilon."""
    inst = InstrumentMetadata(
        instrument_id=req.instrument_id,
        instrument_name="Configured Laboratory Sensor",
        sensor_type=req.sensor_type,
        noise_sigma=req.noise_sigma,
        quantization_bits=req.quantization_bits,
        bias_offset=req.bias_offset,
        calibration_uncertainty=req.calibration_uncertainty,
    )
    model = MeasurementModel(inst)
    t_arr = np.array(req.t)
    x_arr = np.array(req.x_true)

    t_obs, y_obs, err = model.measure(t_arr, x_arr)

    return {
        "t": t_obs.tolist(),
        "y_measured": y_obs.tolist(),
        "y_error": err.tolist(),
        "instrument": inst.model_dump(),
    }


@app.post("/api/v1/constitution/audit")
def audit_hypothesis_constitutionally(
    hypothesis: CandidateHypothesis,
    domain: str = "Physics",
    is_empirical: bool = False,
):
    """Perform Level 1, 2, and 3 Constitutional audit on a candidate hypothesis."""
    result = constitutional_kernel.audit_hypothesis(
        hypothesis=hypothesis,
        domain=domain,
        is_empirical_test=is_empirical,
    )
    return result.model_dump()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
