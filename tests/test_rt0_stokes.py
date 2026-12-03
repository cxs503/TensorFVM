import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_rt0_stokes import mixed, vortex
from tensorfvm.rt0_pressure import project_rt0_velocity


@pytest.mark.parametrize("wall", [True, False])
def test_mixed_pressure_velocity_and_energy(wall):
    for mu in ((.1,10.),(10.,.1),(0.,10.)):
        r = mixed(wall, mu, 1000.)
        assert r["velocity_error_m_s"] < 1e-10
        assert r["pressure_error_Pa"] < 1e-7
        assert r["relative_energy_balance"] < 1e-12
        assert r["divergence_per_s"] < 1e-12
        assert 0 < r["projected_energy_ratio"] < 1
        assert 0 < r["dissipation_fraction"] < 1


def test_decaying_mode_matches_discrete_amplification_and_refines():
    coarse, fine = vortex(8,4), vortex(16,8)
    assert max(coarse["max_mode_error_m_s"], fine["max_mode_error_m_s"]) < 1e-10
    assert fine["spatial_rate_error_per_s"] < coarse["spatial_rate_error_per_s"] / 3.9
    assert fine["temporal_amplitude_error"] < coarse["temporal_amplitude_error"] / 1.8


def test_zero_viscosity_preserves_subcell_projection_and_invalid_viscosity_fails():
    rng = np.random.default_rng(4)
    u, v = rng.normal(size=(4,7)), rng.normal(size=(5,6))
    u[:,[0,-1]] = 0.
    v[[0,-1]] = 0.
    args = (u,v,.01,.1,rng.uniform(size=(4,6)),(1.,1000.))
    ref = project_rt0_velocity(*args,refinement=2)
    zero = project_rt0_velocity(*args,refinement=2,dynamic_viscosities=(0.,0.))
    for name in ("u","v","pressure"):
        np.testing.assert_array_equal(getattr(ref,name),getattr(zero,name))
    for values in ((-1.,0.), (1.,np.nan), (1.,)):
        with pytest.raises(ValueError,match="viscosities"):
            project_rt0_velocity(*args,dynamic_viscosities=values)
