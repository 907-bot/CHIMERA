# CHIMERA System Architecture Document

## Overview

CHIMERA is an Artificial Multiverse Scientific Observatory platform designed to simulate deterministic artificial universes, capture event-sourced telemetry, infer hidden physical laws, and orchestrate adversarial AI scientific societies.

```
                            CHIMERA SYSTEM
                                   │
               ┌───────────────────┴───────────────────┐
               ▼                                       ▼
    DETERMINISTIC SIMULATION                     AI SCIENTISTS
    • Vectorized Numerical Solvers              • Hypothesis Formulation
    • Deterministic Physics/Chemistry           • Adversarial Debate (Bull/Bear/Skeptic)
    • Exact Seed & Trajectory History           • Counterfactual Experiment Design
    • Independent of LLM (Zero Hallucination)   • Mathematical Intuition & Synthesis
               │                                       │
               └───────────────────┬───────────────────┘
                                   ▼
                         UNIVERSAL OBSERVATORY
                        (Event-Sourced Truth)
```

## Monorepo Layout

- `packages/core/`: Foundation data structures (`WorldState`, `Vector2D`, `Particle`, serialization, SHA-256 state hashing).
- `packages/physics/`: Integrators (RK4, Symplectic Verlet), force fields, elastic collision dynamics, energy metrics.
- `packages/cosmology/`: 3D Symplectic N-body gravitational integrator and coupled latitudinal planetary climate models.
- `packages/observatory/`: Event-sourced logging pipeline, DuckDB/Parquet time-series telemetry store.
- `packages/symbolic/`: Symbolic regression discovery engine (SINDy), benchmark worlds, Pareto frontier selection, and hypothesis registry.
- `packages/agents/`: Multi-agent debate state machines (Bull, Bear, Skeptic, Arbiter) and hypothesis provenance DAGs.
- `packages/chemistry/`: Mass-action chemical kinetics solvers and autocatalytic cycle detection algorithms.
- `packages/alife/`: Evolutionary artificial life engine with metabolic budgets and genetic inheritance.
- `packages/civilization/`: Multi-generation in-world scientific observer academy and peer-review consensus simulator.
- `packages/continuum/`: 2D Incompressible Navier-Stokes and Maxwell electromagnetic field solvers.
- `packages/quantum/`: Discrete lattice Schrödinger equation solver with unitary decoherence branching.
- `apps/api/`: FastAPI microservice gateway exposing REST endpoints for trajectory slicing, multiverse sweeps, and discovery.
- `apps/web/`: Web Observatory frontend featuring an interactive Three.js 3D Holodeck and 2D canvas timeline scrubber.
- `apps/cli/`: Typer CLI runner for simulations and benchmarks.
- `tests/`: Unit tests (`tests/unit/`) and scientific verification benchmarks (`tests/scientific/`).

## Data Flow Pipeline

1. **Simulation**: `DeterministicEngine` steps `WorldState` through time using `VerletIntegrator` or `RK4Integrator`.
2. **Observatory**: Trajectory snapshots and interaction events (`COLLISION`, `ENERGY_MEASURED`) are emitted to the event pipeline and stored in DuckDB.
3. **Symbolic Inference**: Discovery solvers (SINDy/PySR) extract equations from observations without knowing underlying hidden rules.
4. **Adversarial Debate**: Scientific agents formulate hypotheses, generate counterfactual interventions, and debate validity.
5. **Multiverse Sweeps**: Interventions branch into new world families (Family A: initial conditions, Family B: chaos/Lyapunov, Family C: parameter sweeps, Family D: checkpoint branches).
