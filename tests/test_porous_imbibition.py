"""Independent-reference, conservation, bound, and failure-path checks."""

from dataclasses import replace
from copy import deepcopy

import numpy as np
import pytest
import torch

from tensorfvm.porous_imbibition import (
    BrooksCoreyParameters, ImbibitionConfig, _tridiagonal,
    capillary_diffusivity, solve_countercurrent,
)
from tensorfvm.verification.mcwhorter import (
    _reference_diffusivity, assess_solution, run_study, similarity_reference,
)


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("kwargs", [
    {"porosity": 0}, {"permeability_m2": -1}, {"entry_pressure_pa": float("nan")},
    {"residual_wetting": 0.6, "residual_nonwetting": 0.5},
    {"wetting_viscosity_pa_s": 0}, {"nonwetting_density_kg_m3": float("inf")},
])
def test_material_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        BrooksCoreyParameters(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"cells": 2}, {"cells": True}, {"max_dt_s": 0}, {"final_time_s": float("nan")},
    {"potential_points": 128}, {"newton_tolerance": -1},
])
def test_config_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        ImbibitionConfig(**kwargs)


def test_diffusivity_matches_independent_mobility_pressure_expression():
    p = BrooksCoreyParameters()
    s = torch.linspace(p.residual_wetting, 1 - p.residual_nonwetting, 151,
                       dtype=torch.float64)
    actual = capillary_diffusivity(s, p).numpy()
    expected = _reference_diffusivity(s.numpy(), p)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=1e-22)
    assert actual[0] == actual[-1] == 0
    assert np.all(actual[1:-1] > 0)
    with pytest.raises(ValueError):
        capillary_diffusivity(torch.tensor([0.05], dtype=torch.float64), p)


@pytest.mark.parametrize("size", [3, 7, 16, 37])
def test_cyclic_reduction_against_independent_dense_linear_solve(size):
    rng = np.random.default_rng(412)
    lower = -rng.uniform(0.1, 0.8, size)
    upper = -rng.uniform(0.1, 0.8, size)
    lower[0], upper[-1] = 0, 0
    diagonal = 1 + abs(lower) + abs(upper)
    rhs = rng.normal(size=size)
    matrix = np.diag(diagonal) + np.diag(lower[1:], -1) + np.diag(upper[:-1], 1)
    actual = _tridiagonal(*(torch.tensor(a, dtype=torch.float64)
                            for a in (lower, diagonal, upper, rhs))).numpy()
    np.testing.assert_allclose(actual, np.linalg.solve(matrix, rhs), rtol=1e-13, atol=1e-13)


def test_integral_reference_converges_and_closes_its_integrated_inflow():
    low = similarity_reference(points=2049)
    high = similarity_reference(points=4097)
    edges = np.linspace(0, 2.0, 1001)
    time_s = 3e6
    reference_volume = high.imbibed_volume_m(time_s)
    for ref in (low, high):
        s = ref.cell_averages(edges, time_s)
        integrated_volume = ref.parameters.porosity * np.sum(
            (s - ref.parameters.residual_wetting) * np.diff(edges))
        assert abs(integrated_volume - ref.imbibed_volume_m(time_s)) / reference_volume < 2e-6
        assert ref.integral_residual < 1e-12
        assert ref.front_m(time_s) < 1.9
    difference = np.sum(abs(low.cell_averages(edges, time_s)
                            - high.cell_averages(edges, time_s)) * np.diff(edges))
    assert difference * high.parameters.porosity / reference_volume < 2e-5


@pytest.fixture(scope="module")
def grid_pair():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    p = BrooksCoreyParameters()
    reference = similarity_reference(p, points=4097)
    results = [solve_countercurrent(ImbibitionConfig(cells=n, max_dt_s=5000), p)
               for n in (80, 160)]
    yield reference, results
    torch.set_num_threads(previous)


def test_finite_volumes_reproduce_integral_reference_and_refine(grid_pair):
    reference, results = grid_pair
    rows = [assess_solution(result, reference)[0] for result in results]
    assert all(row["passed"] for row in rows), rows
    assert rows[1]["profile_l1"] < rows[0]["profile_l1"]
    assert rows[1]["profile_l1"] < 0.005
    # Pure endpoint averaging would return the initial state; require actual
    # fluid entry and counter-current non-wetting exit, both with correct signs.
    assert rows[1]["imbibed_volume_m"] > 0.07
    assert rows[1]["nonwetting_mass_change_kg_m2"] < -70


def test_both_phase_mass_ledgers_bounds_and_counterflow(grid_pair):
    _, results = grid_pair
    for result in results:
        p = result.parameters
        assert len(result.history) > 2
        assert all(h["wetting_balance_error_m"] ** 2 < 1e-20 for h in result.history)
        assert all(h["nonwetting_balance_error_m"] ** 2 < 1e-20 for h in result.history)
        assert float(result.wetting_saturation.min()) >= p.residual_wetting - 1e-12
        assert float(result.wetting_saturation.max()) <= 1 - p.residual_nonwetting + 1e-12
        assert float(result.wetting_flux_m_s[0]) > 0
        assert float(result.nonwetting_flux_m_s[0]) < 0
        assert float(result.wetting_flux_m_s[-1]) == 0
        assert result.cumulative_wetting_inflow_m == -result.cumulative_nonwetting_inflow_m


def test_maximum_time_step_halving_has_small_effect(grid_pair):
    reference, results = grid_pair
    coarse = results[-1]
    fine = solve_countercurrent(replace(coarse.config, max_dt_s=2500), coarse.parameters)
    difference = (coarse.parameters.porosity * coarse.config.length_m / coarse.config.cells
                  * float((coarse.wetting_saturation - fine.wetting_saturation).abs().sum())
                  / reference.imbibed_volume_m(coarse.config.final_time_s))
    assert difference < 0.005
    assert assess_solution(fine, reference)[0]["passed"]


def test_parameter_mismatch_and_failed_iteration_are_not_reported_as_success(grid_pair):
    _, results = grid_pair
    mismatched = similarity_reference(replace(results[0].parameters, permeability_m2=2e-13))
    with pytest.raises(ValueError, match="parameters must match"):
        assess_solution(results[0], mismatched)
    with pytest.raises(RuntimeError, match="budget"):
        solve_countercurrent(ImbibitionConfig(cells=20, max_steps=1))
    with pytest.raises(RuntimeError, match="did not converge"):
        similarity_reference(max_iterations=1)


def test_reference_cannot_certify_a_domain_reached_by_the_front(grid_pair):
    reference, _ = grid_pair
    shortened = solve_countercurrent(ImbibitionConfig(cells=40, length_m=1.0, max_dt_s=5000))
    row, _ = assess_solution(shortened, reference)
    gate = next(m for m in row["metrics"] if m["name"] == "reference_front_fraction")
    assert not gate["passed"]
    assert not row["passed"]


def test_campaign_rejects_stale_output_and_inadequate_grid_ladder(tmp_path):
    with pytest.raises(ValueError, match="three"):
        run_study(tmp_path, cells=(100, 200))
    (tmp_path / "stale.json").write_text("{}")
    with pytest.raises(ValueError, match="empty"):
        run_study(tmp_path)


@pytest.mark.parametrize("field", ["wetting_saturation", "x_m", "wetting_flux_m_s",
                                  "cumulative_wetting_inflow_m", "cumulative_nonwetting_inflow_m",
                                  "history_nonlinear_residual", "history_wetting_balance_error_m",
                                  "history_nonwetting_inventory_change_m"])
def test_nonfinite_evidence_cannot_pass(grid_pair, field):
    reference, results = grid_pair
    contaminated = deepcopy(results[0])
    if field.startswith("history_"):
        # A NaN after the first item must not disappear in a max() reduction.
        contaminated.history[1][field.removeprefix("history_")] = float("nan")
    elif field.startswith("cumulative_"):
        setattr(contaminated, field, float("nan"))
    else:
        getattr(contaminated, field)[-1] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        assess_solution(contaminated, reference)


@pytest.mark.parametrize("phase", ["wetting", "nonwetting"])
def test_final_boundary_ledger_is_checked_against_the_actual_field(grid_pair, phase):
    reference, results = grid_pair
    corrupted = deepcopy(results[0])
    name = f"cumulative_{phase}_inflow_m"
    setattr(corrupted, name, getattr(corrupted, name) + 0.01)
    row, _ = assess_solution(corrupted, reference)
    assert not row["passed"]
    assert row[f"{phase}_balance_relative"] > 0.1


@pytest.mark.parametrize("corruption", ["final_time", "dt", "coordinates", "shape"])
def test_history_and_grid_must_describe_the_claimed_solution(grid_pair, corruption):
    reference, results = grid_pair
    corrupted = deepcopy(results[0])
    if corruption == "final_time":
        corrupted.history[-1]["time_s"] = 1.0
    elif corruption == "dt":
        corrupted.history[1]["dt_s"] *= 2
    elif corruption == "coordinates":
        corrupted.x_m[1] += 0.01
    else:
        corrupted.wetting_flux_m_s = corrupted.wetting_flux_m_s[:-1]
    with pytest.raises(ValueError, match="time|grid|malformed"):
        assess_solution(corrupted, reference)
