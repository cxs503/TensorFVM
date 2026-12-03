import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_hysing_pressure_energy_step import measure
from tensorfvm.bounded_plic_pressure import project_bounded_plic_velocity
from tensorfvm.plic_pressure import project_plic_velocity


def test_frozen_spike_matches_independent_streamfunction_and_energy_boundary():
    path = (Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
            / "moving_pressure_spike_input.json")
    report = measure(json.loads(path.read_text()))
    for row in report["fits"]:
        assert row["unbounded"]["energy_ratio"] > 1.2
        assert row["bounded"]["energy_ratio"] == pytest.approx(1., abs=1e-12)
        assert row["bounded"]["max_divergence_per_s"] < 1e-9
        assert 0 < row["weight"] < 1
        assert row["weight"] == pytest.approx(row["reference_weight"], abs=1e-12)
        assert row["max_velocity_error_m_s"] < 1e-12


def test_energy_decreasing_pure_fluid_projection_is_preserved():
    rng = np.random.default_rng(392)
    u, v = rng.normal(size=(8, 12)), rng.normal(size=(9, 11))
    u[:, [0, -1]] = 0.
    v[[0, -1]] = 0.
    args = (u, v, 0.002, 0.03, np.ones((8, 11)), (1., 1000.))
    expected = project_plic_velocity(*args)
    result = project_bounded_plic_velocity(*args)
    assert result.interface_weight == 1.
    for name in ("pressure", "u", "v"):
        np.testing.assert_array_equal(getattr(expected, name), getattr(result, name))
