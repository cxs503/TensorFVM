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


@pytest.mark.parametrize("ratio", [.01,100.])
def test_inherited_oblique_parent_planes_transmit_constant_traction(ratio):
    result = layer(32,30.,.375,ratio,True,pressure_geometry="elvira",inherit_geometry=True)
    assert result["max_h_force_over_traction"] < 1.e-10
    assert result["dissipation_test"] > 0.
    assert result["transpose_defect"] < 1.e-10


def test_pressure_aligned_stress_and_independent_refit_agree_for_axis_aligned_layer():
    rng = np.random.default_rng(9)
    u, v = rng.normal(size=(6,9)), rng.normal(size=(7,8))
    u[:, [0,-1]] = 0.
    v[[0,-1]] = 0.
    phase = np.broadcast_to(np.clip(2.375-np.arange(6),0.,1.)[:,None],(6,8)).copy()
    args = (u,v,.005,.1,phase,(1.,1000.))
    opts = dict(dynamic_viscosities=(.1,10.),refinement=2,pressure_reconstruction="youngs")
    a = project_rt0_velocity(*args,**opts,planar_viscous_stress=True)
    b = project_rt0_velocity(*args,**opts,pressure_aligned_stress=True)
    for key in ("u","v","pressure"):
        np.testing.assert_allclose(getattr(a,key),getattr(b,key),rtol=1.e-12,atol=1.e-12)
