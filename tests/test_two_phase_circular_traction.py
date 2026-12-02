import pytest
import torch

from scripts.verify_hysing_circular_traction import annulus
from scripts.verify_hysing_units import make_hysing_solver


def test_circular_couette_stress_convergence_and_rigid_rotation():
    coarse, fine = [annulus(n, "harmonic", ratio=1.) for n in (32,64)]
    assert coarse["normal_x_error_pa"]["rms"]/fine["normal_x_error_pa"]["rms"] > 3.5
    reference = annulus(32, "geometric_elvira", ratio=100.)
    rotated = annulus(32, "geometric_elvira", ratio=100., rotation=1.7)
    for quantity in ("normal_x_error_pa", "normal_y_error_pa", "shear_error_pa", "h_force_y_error_pa"):
        assert rotated[quantity]["rms"] == pytest.approx(reference[quantity]["rms"], abs=1.e-12)
    assert reference["h_force_y_error_pa"]["rms"] < .06


def test_independent_stress_normals_preserve_the_selected_phase_fluxes():
    def solver(transport, stress=None):
        return make_hysing_solver(2, 8, "plic", conservative_stress=True, harmonic_vertex=True,
                                  plic_normal=True, plic_vertex=True, planar_shear=True, mass_momentum=True,
                                  record_plic_fluxes=True, reconstruction=transport, stress_reconstruction=stress)

    base, split, geometric = solver("youngs"), solver("youngs", "elvira"), solver("elvira")
    for coefficient in ("_normal_viscosities", "_stress_viscosities"):
        torch.testing.assert_close(getattr(split, coefficient)(), getattr(geometric, coefficient)())
    y, n = base._stress_viscosities()[0], split._stress_viscosities()[0]
    assert float((y-n).abs().max()) > 1.e-4
    for s in (base, split):
        s.v[1:-1] = .01
        s.step(.0001)
    for key in ("gas_flux_x", "gas_flux_y"):
        torch.testing.assert_close(base.plic_flux_ledger[key], split.plic_flux_ledger[key], atol=0., rtol=0.)
    torch.testing.assert_close(base.alpha, split.alpha, atol=0., rtol=0.)
