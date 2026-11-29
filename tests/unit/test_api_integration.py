"""Integration tests for CHIMERA FastAPI Gateway endpoints.

Verifies:
- Multiverse branching regression fix (req.base_config.world_id)
- 3D Symplectic N-Body cosmology trajectory simulation
- In-world scientific civilization simulation
- Adversarial peer review debate endpoint
- 2D deterministic particle simulation and DuckDB trajectory retrieval
- Chemistry mass-action kinetics simulation
"""

import pytest
from fastapi.testclient import TestClient
from apps.api.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "chimera-observatory-api"


def test_multiverse_branch_regression(client):
    """Regression test: verify POST /api/v1/multiverse/branch does not crash with NameError."""
    payload = {
        "base_config": {
            "world_id": "test_parent_branch_world",
            "seed": 42,
            "num_particles": 6,
            "dt": 0.02,
        },
        "total_steps": 20,
        "branch_specs": [
            {
                "parent_world_id": "test_parent_branch_world",
                "branch_step": 10,
                "child_world_id": "child_timeline_01",
                "velocity_perturbations": {"0": {"x": 1.5, "y": 0.0}},
            }
        ],
    }
    response = client.post("/api/v1/multiverse/branch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["parent_world_id"] == "test_parent_branch_world"
    assert "child_timeline_01" in data["timelines"]


def test_cosmology_3d_trajectory_endpoint(client):
    """Verify genuine 3D Symplectic N-Body simulation returns 3D body coordinates and energy metrics."""
    payload = {
        "steps": 25,
        "dt": 0.02,
        "softening": 0.05,
    }
    response = client.post("/api/v1/cosmology/simulate-trajectory", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_steps"] == 25
    assert "trajectory" in data
    assert len(data["trajectory"]) == 25

    frame0 = data["trajectory"][0]
    assert "step" in frame0
    assert "bodies" in frame0
    assert len(frame0["bodies"]) == 4

    body0 = frame0["bodies"][0]
    assert len(body0["position"]) == 3  # (x, y, z) 3D coordinate
    assert len(body0["velocity"]) == 3  # (vx, vy, vz) 3D velocity
    assert "total_energy" in frame0
    assert data["energy_drift_pct"] >= 0.0


def test_civilization_simulate_endpoint(client):
    """Verify in-world scientific civilization simulation returns paradigms and observers."""
    response = client.post("/api/v1/civilization/simulate?generations=3&num_observers=4")
    assert response.status_code == 200
    data = response.json()
    assert "civilization_id" in data
    assert "paradigm_count" in data
    assert "accuracy_vs_ground_truth" in data
    assert len(data["observers"]) == 4


def test_debate_conduct_endpoint(client):
    """Verify adversarial debate endpoint produces an Arbiter decision."""
    payload = {"world_id": "harmonic_spring"}
    response = client.post("/api/v1/debate/conduct", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "verdict" in data
    assert "decision" in data["verdict"]
    assert data["verdict"]["decision"] in ["ACCEPT", "REJECT", "ACCEPTED", "REJECTED"]


def test_sim_run_and_trajectory_playback(client):
    """Verify 2D deterministic particle simulation and trajectory retrieval from DuckDB."""
    run_payload = {
        "world_id": "test_playback_world_01",
        "seed": 100,
        "num_particles": 6,
        "dt": 0.02,
        "steps": 20,
        "integrator_type": "VERLET",
    }
    run_res = client.post("/api/v1/sim/run", json=run_payload)
    assert run_res.status_code == 200

    traj_res = client.get("/api/v1/observatory/trajectory/test_playback_world_01")
    assert traj_res.status_code == 200
    traj_data = traj_res.json()
    assert traj_data["world_id"] == "test_playback_world_01"
    assert len(traj_data["states"]) == 21
    assert len(traj_data["states"][0]["particles"]) == 6


def test_chemistry_simulate_endpoint(client):
    """Verify Brusselator chemical kinetics simulation."""
    payload = {
        "network_name": "brusselator",
        "steps": 50,
        "dt": 0.02,
    }
    response = client.post("/api/v1/chemistry/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "species" in data
    assert "concentrations_history" in data
    assert "autocatalysis_analysis" in data
