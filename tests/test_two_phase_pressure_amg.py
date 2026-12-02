import pytest

@pytest.mark.parametrize("case", [1, 2])
def test_sealed_amg_projection_recovers_manufactured_pressure_and_solenoidal_velocity(case):
    pytest.importorskip("pyamg")
    from scripts.verify_hysing_pressure_amg import manufactured

    run = manufactured(8, "amg", case)
    assert run["converged"]
    assert run["pressure_max_error_pa"] < 5.e-9
    assert abs(run["pressure_mean_pa"]) < 1.e-10
    assert run["velocity_max_error_m_s"] < 1.e-10
    assert run["divergence_max_s_inv"] < 1.e-8


def test_sealed_amg_tracks_phase_first_momentum_step():
    pytest.importorskip("pyamg")
    from scripts.verify_hysing_pressure_amg import coupled

    run = coupled(8, 5)
    assert run["iterations"]["amg"] < run["iterations"]["jacobi"]
    assert run["maximum_field_difference"]["pressure_pa"] < 1.e-5
    assert run["maximum_field_difference"]["alpha"] < 1.e-9
    assert run["maximum_field_difference"]["velocity_m_s"] < 1.e-8


@pytest.mark.parametrize("method", ["amg", "unknown"])
def test_pressure_preconditioner_rejects_inapplicable_config(method):
    from tensorfvm.two_phase_solver import TwoPhaseConfig

    with pytest.raises(ValueError, match="preconditioner"):
        TwoPhaseConfig(pressure_preconditioner=method)


def test_amg_cycle_keeps_the_constant_gauge_mode_and_is_symmetric_positive():
    pytest.importorskip("pyamg")
    import torch
    from tensorfvm.two_phase_solver import TwoPhaseSolver

    generator = torch.Generator().manual_seed(408)
    shape = (13, 9)
    east = .25 + torch.rand(shape, dtype=torch.float64, generator=generator)
    north = 2. + torch.rand(shape, dtype=torch.float64, generator=generator)
    east[:, -1] = north[-1] = 0.
    diag = east + east.roll(1, 1) + north + north.roll(1, 0)
    gauge = diag.mean()
    apply = TwoPhaseSolver._sealed_amg_preconditioner(diag, east, north, gauge)
    torch.testing.assert_close(apply(torch.ones_like(diag)), torch.ones_like(diag)/gauge)
    a, b = [torch.randn(shape, dtype=torch.float64, generator=generator) for _ in range(2)]
    assert float((a*apply(a)).sum()) > 0.
    torch.testing.assert_close((a*apply(b)).sum(), (b*apply(a)).sum(), rtol=1.e-12, atol=1.e-12)
