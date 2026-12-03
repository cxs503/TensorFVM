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
    apply = TwoPhaseSolver._pressure_amg_preconditioner(diag, east, north, gauge)
    torch.testing.assert_close(apply(torch.ones_like(diag)), torch.ones_like(diag)/gauge)
    a, b = [torch.randn(shape, dtype=torch.float64, generator=generator) for _ in range(2)]
    assert float((a*apply(a)).sum()) > 0.
    torch.testing.assert_close((a*apply(b)).sum(), (b*apply(a)).sum(), rtol=1.e-12, atol=1.e-12)


def test_atmospheric_amg_recovers_absolute_pressure_and_corrects_the_open_face():
    pytest.importorskip("pyamg")
    from scripts.verify_atmospheric_pressure_amg import manufactured

    result = manufactured(20, 30, "amg")
    assert result["converged"]
    assert result["pressure_mean_pa"] == pytest.approx(result["exact_mean_pa"], abs=1.e-9)
    assert result["pressure_max_error_pa"] < 1.e-8
    assert result["velocity_max_error_m_s"] < 1.e-10
    assert result["divergence_max_s_inv"] < 1.e-8


def test_atmospheric_amg_preserves_coupled_capillary_wave_history():
    pytest.importorskip("pyamg")
    from scripts.verify_capillary_mode_signal import measure

    options = dict(vof_scheme="plic", atmospheric_plic_compression=True,
                   curvature="graph_height", right_angle_sidewalls=True)
    reference = measure(20, 30, 0., .074, .1, **options)
    actual = measure(20, 30, 0., .074, .1, pressure_preconditioner="amg", **options)
    assert actual["steps"] == reference["steps"]
    assert actual["steps"] > 1
    assert len(actual["signed_mode_samples_s_m"]) == len(reference["signed_mode_samples_s_m"])
    for sample, expected in zip(actual["signed_mode_samples_s_m"], reference["signed_mode_samples_s_m"]):
        assert sample == pytest.approx(expected, abs=1.e-10, rel=0.)


def test_equal_density_wave_reuses_cycle_without_changing_projection():
    pytest.importorskip("pyamg")
    from scripts.verify_constant_pressure_amg import compare

    result = compare(16, 5)
    assert result["hierarchy_builds"] == [1, 5]
    assert result["maximum_field_difference"] == 0.
    assert result["maximum_iteration_difference"] == 0


def test_uniform_amg_checkpoint_rebuilds_and_resumes_same_wave():
    import io
    import torch
    pytest.importorskip("pyamg")
    from tensorfvm.vof_free_surface_verification import CapillaryWaveConfig, _standing_wave_initial_state

    config = CapillaryWaveConfig(nx=16, ny=16, rho_liquid=1., rho_gas=1.,
                                 sealed_lid=True, pressure_preconditioner="amg")
    solver, *_ = _standing_wave_initial_state(config, 0., 1., "graph_height", True, "plic")
    dt = .1 * solver.stable_time_step()
    solver.step(dt)
    diag, east, north, gauge, cycle = solver._uniform_amg_cache
    assert solver._step_amg_preconditioner(diag, east, north, gauge) is cycle
    assert solver._step_amg_preconditioner(diag, east, north, gauge * 2) is not cycle
    data = io.BytesIO()
    torch.save(solver, data)
    data.seek(0)
    resumed = torch.load(data, weights_only=False)
    assert not hasattr(resumed, "_uniform_amg_cache")
    solver.step(dt)
    resumed.step(dt)
    assert resumed._uniform_amg_cache[-1] is not solver._uniform_amg_cache[-1]
    for field in ("alpha", "u", "v", "p"):
        assert torch.equal(getattr(solver, field), getattr(resumed, field))


@pytest.mark.parametrize("method", ["jacobi", "amg"])
def test_warm_projection_uses_the_same_tolerance_before_and_during_cg(method):
    if method == "amg":
        pytest.importorskip("pyamg")
    from scripts.verify_hysing_pressure_amg import manufactured

    close = manufactured(8, method, initial_pressure_scale=1. + 1.e-12)
    assert close["converged"] and close["iterations"] == 0
    assert 0. < close["residual"] <= max(1.e-14, 1.e-10 * close["rhs_norm"])
    assert close["velocity_max_error_m_s"] < 1.e-11
    farther = manufactured(8, method, initial_pressure_scale=1.01)
    assert farther["iterations"] > 0 and farther["converged"]
    assert farther["pressure_max_error_pa"] < 1.e-8


@pytest.mark.parametrize("invalid", [0., -1e-12, float("nan"), float("inf"), 1.])
def test_pressure_residual_tolerance_has_a_finite_positive_range(invalid):
    from tensorfvm.two_phase_solver import TwoPhaseConfig

    with pytest.raises(ValueError, match="pressure_rtol"):
        TwoPhaseConfig(pressure_rtol=invalid)


def test_pressure_tolerance_controls_warm_start_acceptance():
    from scripts.verify_hysing_pressure_amg import manufactured

    scale = 1. + 3.e-9
    loose = manufactured(8, "jacobi", initial_pressure_scale=scale, pressure_rtol=1e-8)
    tight = manufactured(8, "jacobi", initial_pressure_scale=scale, pressure_rtol=1e-12)
    assert loose["converged"] and loose["iterations"] == 0
    assert tight["converged"] and tight["iterations"] > 0
    assert tight["residual"] <= max(1e-14, 1e-12*tight["rhs_norm"])
    assert tight["velocity_max_error_m_s"] < loose["velocity_max_error_m_s"]


@pytest.mark.parametrize("warm", [None, .99])
def test_scaled_projection_uses_same_physical_residual_for_cold_and_warm_starts(warm):
    from scripts.verify_hysing_pressure_amg import manufactured
    from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales

    native = manufactured(8, "jacobi", initial_pressure_scale=warm)
    scaled = manufactured(8, "jacobi", initial_pressure_scale=warm,
                          unit_scales=HysingUnitScales(.25, 2.**20, 1024.))
    assert scaled["converged"] and scaled["iterations"] == native["iterations"]
    assert scaled["pressure_max_error_pa"] < 5e-9
    assert scaled["velocity_max_error_m_s"] < 1e-10


@pytest.mark.parametrize("atol", [-1., float("inf"), float("nan")])
def test_projection_absolute_tolerance_requires_finite_nonnegative_value(atol):
    from tensorfvm.two_phase_solver import TwoPhaseConfig

    with pytest.raises(ValueError, match="projection_atol"):
        TwoPhaseConfig(projection_atol=atol)
