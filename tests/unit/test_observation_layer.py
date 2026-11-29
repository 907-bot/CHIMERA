"""Unit tests for Reality-Check & Instrument Observation Layer (v8.0)."""

import pytest
import numpy as np
from packages.observatory.observation_layer import (
    InstrumentMetadata,
    MeasurementModel,
    create_formal_observation,
    get_real_pendulum_laboratory_dataset,
    get_real_chemical_kinetics_dataset,
    get_real_orbital_astrometry_dataset,
)


def test_measurement_model_degradation():
    """Verify instrument model applies noise, bias, quantization, and calibration uncertainty."""
    inst = InstrumentMetadata(
        instrument_id="TEST-SENSOR-01",
        instrument_name="Test Digital Sensor",
        sensor_type="Accelerometer",
        noise_sigma=0.03,
        quantization_bits=8,
        bias_offset=0.05,
        calibration_uncertainty=0.01,
    )

    model = MeasurementModel(inst)
    t = np.linspace(0.0, 5.0, 100)
    x_true = np.sin(t)

    t_obs, y_obs, err = model.measure(t, x_true, seed=42)

    assert len(y_obs) == 100
    assert len(err) == 100
    # Values should be perturbed by bias and noise
    assert not np.allclose(y_obs, x_true)
    # Mean error should reflect noise_sigma and calibration uncertainty
    assert np.all(err > 0.03)


def test_formal_observation_provenance_hash():
    """Verify tamper-evident cryptographic provenance hashes on observations."""
    inst = InstrumentMetadata(
        instrument_id="INST-PROV-99",
        instrument_name="Optical Sensor",
        sensor_type="Photodiode",
    )
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 0.5, 0.25])
    err = np.array([0.01, 0.01, 0.01])

    obs1 = create_formal_observation("Run Alpha", "LABORATORY_EXPERIMENT", inst, t, y, err, units="V")
    obs2 = create_formal_observation("Run Alpha", "LABORATORY_EXPERIMENT", inst, t, y, err, units="V")

    assert obs1.raw_data_checksum == obs2.raw_data_checksum
    assert obs1.provenance_hash == obs2.provenance_hash
    assert len(obs1.provenance_hash) == 64  # SHA-256


def test_real_world_benchmark_datasets():
    """Verify loading and integrity of synthetic benchmark and sensor simulation datasets."""
    pendulum_obs = get_real_pendulum_laboratory_dataset()
    chem_obs = get_real_chemical_kinetics_dataset()
    astro_obs = get_real_orbital_astrometry_dataset()

    assert not pendulum_obs.is_empirical_ground_truth
    assert pendulum_obs.source_type == "SYNTHETIC_BENCHMARK"
    assert len(pendulum_obs.observed_values) == 500
    assert pendulum_obs.units == "rad"
    assert "Rotary Encoder" in pendulum_obs.instrument.instrument_name

    assert not chem_obs.is_empirical_ground_truth
    assert chem_obs.source_type == "SYNTHETIC_BENCHMARK"
    assert len(chem_obs.observed_values) == 300
    assert chem_obs.units == "mM"

    assert not astro_obs.is_empirical_ground_truth
    assert astro_obs.source_type == "SYNTHETIC_BENCHMARK"
    assert len(astro_obs.observed_values) == 200
    assert astro_obs.units == "m/s"
