import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_rt0_planar_stress import layer
from scripts.verify_rt0_stokes import mixed
from tensorfvm.rt0_pressure import project_rt0_velocity


@pytest.mark.parametrize("ratio", [.01, 100.])
def test_inclined_traction_and_positive_stiffness(ratio):
    baseline = layer(16, 30., .375, ratio, False)
    reconstructed = layer(16, 30., .375, ratio, True)
    assert baseline["max_h_force_over_traction"] > .1
    assert reconstructed["max_h_force_over_traction"] < 1e-11
    assert reconstructed["dissipation_test"] > 0.
    assert reconstructed["transpose_defect"] < 1e-9


def test_planar_coupled_solution_matches_a_dense_mixed_system():
    r = mixed(True, (.1, 10.), 1000., planar=True)
    assert r["velocity_error_m_s"] < 1e-10
    assert r["pressure_error_Pa"] < 1e-7
    assert r["relative_energy_balance"] < 1e-12


def test_planar_stress_requires_viscosity():
    with pytest.raises(ValueError, match="requires dynamic viscosities"):
        project_rt0_velocity(np.zeros((3,4)),np.zeros((4,3)),.01,.1,np.ones((3,3)),(1.,10.),
                             planar_viscous_stress=True)
