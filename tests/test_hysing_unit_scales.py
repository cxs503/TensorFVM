import math

import pytest
import torch

from tensorfvm.twophase_gap.hysing_standard import (
    HysingUnitScales, compare_hysing_trajectory, make_hysing_solver,
)


@pytest.mark.parametrize("value", [0., -1., math.inf, math.nan])
def test_invalid_base_units(value):
    with pytest.raises(ValueError, match="positive and finite"):
        HysingUnitScales(.5, value, 1024.)


def test_explicit_units_restore_si_trajectory():
    curves = {"test": {"centroid_y_m": [(0., .5), (.002, .5)],
                       "rise_velocity_m_s": [(.002, 0.)]}}
    units = HysingUnitScales(.25, .5, 1024.)
    with pytest.raises(ValueError, match="choose"):
        make_hysing_solver(1, 4, "plic", bubble_units=True, unit_scales=units)
    reference = make_hysing_solver(1, 4, "plic", exact_disc=True)
    scaled = make_hysing_solver(1, 4, "plic", unit_scales=units, exact_disc=True)
    assert reference.tp.sigma == scaled.tp.sigma * 1024. * .5**2 * .25
    assert reference.tp.mu_gas == scaled.tp.mu_gas * 1024. * .5 * .25
    expected = compare_hysing_trajectory(reference, curves, .002)
    actual = compare_hysing_trajectory(scaled, curves, .002)
    assert len(expected) == len(actual) == 3
    for row, baseline in zip(actual, expected):
        assert row["bracket_s"] == pytest.approx(baseline["bracket_s"], abs=1e-14)
        assert row["signed_errors"] == pytest.approx(baseline["signed_errors"], abs=1e-12)


def test_density_rescaling_in_atmospheric_column_and_viscous_time_step():
    import torch
    from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver

    scale = 2. ** 40
    solver = TwoPhaseSolver(GridConfig(nx=4, ny=8), TwoPhaseConfig(
        enabled=True, top_atmosphere=True, rho_liquid=1000./scale, rho_gas=1./scale,
        mu_liquid=10./scale, mu_gas=.1/scale, surface_tension=False,
    ))
    solver.set_alpha(torch.zeros_like(solver.alpha))
    expected_dt = .2 * min(solver.dx, solver.dy)**2 / .1
    assert solver.stable_time_step(viscous_safety=.2) == pytest.approx(expected_dt)
    # Uniform tentative downward velocity above the bottom face is exactly the
    # gradient of a linear hydrostatic pressure with zero atmospheric face value.
    v = torch.full_like(solver.v, -.01)
    v[0] = 0.
    p = solver._projection_pressure(solver.u, v, .01)
    y = (torch.arange(solver.ny, dtype=p.dtype) + .5) * solver.dy
    expected = (solver.ny * solver.dy - y)[:, None].expand_as(p)
    torch.testing.assert_close(scale * p, expected, atol=1e-9, rtol=1e-9)
    u, v = solver._velocity_correction(solver.u, v, p, .01)
    assert max(u.abs().max(), v.abs().max()) < 1e-10


def test_campaign_report_identifies_legacy_material_for_old_records(tmp_path):
    from tensorfvm.twophase_gap.campaign import render_report
    from tensorfvm.twophase_gap.hysing_gate import run_hysing_leg

    record = run_hysing_leg(4, end_time=.001)["record"]
    assert record["material_case"] == "legacy_campaign"
    assert (record["density_ratio"], record["viscosity_ratio"]) == (1000., 10.)
    del record["material_case"]
    path = render_report(dict(legs={"legacy": record}, gates=[], all_passed=False),
                         tmp_path / "report.md")
    assert "historical campaign targets" in path.read_text()


def test_off_step_observation_of_a_hydrostatic_interface():
    from scripts.verify_hysing_accepted_brackets import hydrostatic

    result = hydrostatic(8, HysingUnitScales(1., 1., 1.), False)
    assert len(result["samples"]) == 4
    assert result["max_final_face_speed_m_s"] < 1.e-10
    assert result["max_sample_error_m_s"] < 1.e-10


def test_independent_clock_pressure_offset_and_tilt():
    from scripts.verify_rt0_independent_clocks import pressure_difference_metrics

    y, x = torch.meshgrid(torch.arange(4, dtype=torch.float64),
                          torch.arange(6, dtype=torch.float64), indexing="ij")
    tilt = 2*(x-x.mean())-3*(y-y.mean())
    for shift in (-7., 13.):
        values = pressure_difference_metrics(tilt+shift, .25)
        assert values["offset_Pa"] == pytest.approx(shift)
        assert values["mean_free_max_Pa"] == pytest.approx(9.5)
        assert values["gradient_component_max_Pa_m"] == pytest.approx(12.)
    constant = pressure_difference_metrics(torch.ones_like(tilt)*17., .25)
    assert constant["mean_free_rms_Pa"] == constant["x_jump_max_Pa"] == constant["y_jump_max_Pa"] == 0.


def test_pressure_regions_use_both_fields_and_remove_uniform_offset():
    import torch
    from scripts.verify_rt0_independent_clocks import phase_pressure_residuals

    pressure = torch.tensor([[0., 2.], [4., 10.]], dtype=torch.float64)
    liquid = torch.tensor([[1., 0.], [.5, 1.]], dtype=torch.float64)
    other = torch.tensor([[1., 0.], [.5, 0.]], dtype=torch.float64)
    budget = phase_pressure_residuals(pressure, liquid, other, .25, .5)
    assert budget == phase_pressure_residuals(pressure + 20., liquid, other, .25, .5)
    assert budget["peak_cell_center_m"] == [.375, .75]
    assert budget["peak_signed_centered_Pa"] == 6.
    assert budget["regions"]["mixed_or_disagreeing"]["squared_error_sum_Pa2"] == 36.
    assert budget["regions"]["gas"]["squared_error_sum_Pa2"] == 4.
    assert budget["regions"]["liquid"]["squared_error_sum_Pa2"] == 16.
    empty = phase_pressure_residuals(pressure*0, liquid*0, other*0, .25, .5)
    assert empty["regions"]["gas"]["squared_error_share"] == 0.
    assert empty["regions"]["liquid"]["rms_Pa"] is None


def test_reference_quantities_follow_configured_surface_tension_and_gravity():
    from tensorfvm.twophase_gap.hysing_standard import hysing_reference_quantities

    solver = make_hysing_solver(2, 4, "plic", bubble_units=True)
    solver.props.sigma *= 2.
    solver.tp.gravity *= 4.
    q = hysing_reference_quantities(solver)
    assert q["reynolds"] == pytest.approx(70.)
    assert q["eotvos"] == pytest.approx(250.)
    assert q["gravity_time_s"] == pytest.approx(5/14)
    assert q["liquid_inertial_pressure_Pa"] == pytest.approx(1960.)
    assert q["computational_pressure_unit_Pa"] == pytest.approx(490.)


def test_hysing_pressure_scales_follow_active_forces_and_geometry():
    from tensorfvm.twophase_gap.hysing_standard import hysing_pressure_scales, hysing_reference_quantities

    solver = make_hysing_solver(2, 8, "plic", bubble_units=True)
    expected = dict(liquid_inertial_pressure_Pa=490., full_liquid_head_Pa=1960.,
                    diameter_buoyancy_pressure_Pa=489.51, initial_laplace_jump_Pa=7.84)
    assert hysing_pressure_scales(solver) == pytest.approx(expected)
    solver.tp.gravity = 0.
    solver.props.sigma *= 2
    static = hysing_pressure_scales(solver)
    assert static["diameter_buoyancy_pressure_Pa"] == 0.
    assert static["initial_laplace_jump_Pa"] == pytest.approx(15.68)
    assert hysing_reference_quantities(solver)["gravity_time_s"] is None
    solver.props.surface_tension = False
    assert hysing_pressure_scales(solver)["initial_laplace_jump_Pa"] == 0.
    solver.props.sigma = 0.
    assert hysing_reference_quantities(solver)["eotvos"] is None


def test_measured_rise_groups_follow_velocity_and_active_forces():
    from tensorfvm.twophase_gap.hysing_standard import hysing_rise_groups
    for units in (HysingUnitScales(1., 1., 1.), HysingUnitScales(.37, .43, 823.)):
        solver = make_hysing_solver(2, 4, "plic", unit_scales=units)
        groups = hysing_rise_groups(solver, -.14)
        assert groups == pytest.approx(dict(rise_speed_m_s=-.14, reynolds=7.,
                                            weber=5., capillary=5./7., froude=.2))
        at_rest = hysing_rise_groups(solver, 0.)
        assert all(v == 0. for v in at_rest.values())
        no_tension = make_hysing_solver(2, 4, "plic", unit_scales=units, surface_tension=False)
        values = hysing_rise_groups(no_tension, .14)
        assert values["weber"] is None and values["capillary"] is None
        assert values["reynolds"] == pytest.approx(7.)


def test_weber_duration_counts_both_signs_and_clips_time():
    from scripts.verify_hysing_weber_history import measure

    # u goes from -2 to +2 in the first second and stays at +2 for another.
    result = measure([-1, 0, 1, 3], [-2, -2, 2, 2], duration=2., coefficient=1., thresholds=(1., 4.))
    assert result["weber_time_integral_s"] == pytest.approx(4/3 + 4)
    assert result["seconds_strictly_above"] == pytest.approx({"1": 1.5, "4": 0.})
    assert result["first_entry_last_exit_s"] == {"1": [0., 2.], "4": None}
