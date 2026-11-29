# CHIMERA: Artificial Multiverse Scientific Observatory

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Bitwise Reproducible](https://img.shields.io/badge/Determinism-Bitwise%20Verlet-emerald.svg)]()
[![Docker Ready](https://img.shields.io/badge/Docker-compose%20ready-blue.svg)]()

> **Core Principle:** The LLM is NEVER the simulator. The simulation engine is 100% deterministic, testable, and independent of LLMs.

CHIMERA is a computational scientific laboratory designed to simulate deterministic artificial universes, capture event-sourced telemetry in DuckDB, infer hidden physical laws blindly via symbolic regression (SINDy/PySR), and orchestrate adversarial scientific societies (Bull, Bear, Skeptic) that debate evidence and design counterfactual falsification experiments.

---

## Architecture Overview

```
                                  CHIMERA SYSTEM
                                         │
                     ┌───────────────────┴───────────────────┐
                     ▼                                       ▼
          DETERMINISTIC SIMULATION                  SCIENTIFIC REASONING
     • 2D Classical Particle Engine             • Blind Symbolic Discovery (SINDy)
     • 3D Symplectic N-Body Orbitals            • Adversarial Society (Bull/Bear/Skeptic)
     • Prebiotic Kinetics & Autocatalysis       • Counterfactual Interventions
     • Incompressible Navier-Stokes & Fields    • In-World Scientific Academies
                     │                                       │
                     └───────────────────┬───────────────────┘
                                         ▼
                            THE UNIVERSAL OBSERVATORY
                        (DuckDB Telemetry + Three.js 3D)
```

### Monorepo Structure

* **`packages/core/`**: Foundation models (`WorldState`, `Vector2D`, `Particle`, SHA256 bitwise hashing).
* **`packages/physics/`**: Numerical integrators (Velocity-Verlet, RK4), pairwise gravitational/Lennard-Jones force fields, and Hamiltonian energy conservation metrics.
* **`packages/cosmology/`**: 3D Symplectic N-body gravitational integrator for multi-planetary and galactic orbits coupled with latitudinal climate models.
* **`packages/observatory/`**: Columnar event storage backed by DuckDB and Parquet with trajectory slicing and feature extraction.
* **`packages/symbolic/`**: SINDy & ODE discovery engine with automated Pareto-frontier selection and benchmark candidate hypotheses.
* **`packages/agents/`**: Adversarial peer review state machines (`Bull`, `Bear`, `Skeptic`, and `Arbiter`) with DAG hypothesis provenance graphs.
* **`packages/chemistry/`**: Reaction network kinetics and autocatalytic cycle detection algorithms.
* **`packages/alife/`**: Evolutionary biology engine with metabolic budgets and genetic inheritance.
* **`packages/civilization/`**: Multi-generational in-world observer academies performing consensus peer review.
* **`packages/continuum/`**: 2D Navier-Stokes fluid advection and Maxwell electromagnetic wave fields.
* **`packages/quantum/`**: Discrete lattice Schrödinger equation solver with unitary decoherence branching.
* **`apps/api/`**: FastAPI service gateway exposing REST endpoints for simulation, trajectory slicing, and discovery.
* **`apps/web/`**: Interactive 3D WebGL (Three.js) Holodeck viewport and 2D canvas timeline scrubber.
* **`apps/cli/`**: Typer command-line interface for running automated multiverse sweeps.

---

## Quickstart

### 1. Local Python Setup

```bash
# Clone repository
git clone https://github.com/907-bot/CHIMERA.git
cd CHIMERA

# Install dependencies in editable mode
pip install -e ".[dev]"

# Run test suite (159+ passing tests)
pytest

# Launch FastAPI and Observatory Web Dashboard
uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Visit the Observatory at `http://localhost:8000` or API documentation at `http://localhost:8000/docs`.

### 2. Docker Compose Deployment

```bash
docker compose up --build
```

---

## 3D Cosmological Holodeck & Scientific Features

1. **Genuine 3D WebGL Viewport (`apps/web`)**:
   - Render 3D Symplectic N-Body orbits streamed live from `POST /api/v1/cosmology/simulate-trajectory`.
   - Full 3D camera control (`OrbitControls`: orbit, pan, zoom, track body).
   - Dynamic orbital trail buffers and real-time Hamiltonian energy drift tracking.

2. **Event-Sourced Trajectory Scrubbing**:
   - 2D Classical particle simulation records state slices directly into DuckDB (`/api/v1/sim/run`).
   - Interactive timeline scrubber enables sub-step time travel through immutable state history.

3. **Autonomous Falsification**:
   - Adversarial AI agents debate hypotheses, evaluate empirical residuals, and execute counterfactual interventions.
   - 100% deterministic testable execution with optional LLM reasoning adapters.

---

## Verification & Testing

CHIMERA is rigorously verified against scientific benchmarks:

```bash
# Run unit and scientific validation suite
pytest -v

# Run verification on 3D cosmological energy conservation
pytest tests/scientific/ -k "cosmology or civilization"
```
