import math

import pytest
import torch

from scripts.verify_hysing_reversing_vortex import run
from tensorfvm.vof_verification.cases import sample_faces, single_vortex_case


def test_vortex_velocity_reverses_on_matching_intervals():
    case = single_vortex_case()
    forward = sample_faces(case, 12, 12, 1., 1.125)
    backward = sample_faces(case, 12, 12, 6.875, 7.)
    for v, w in zip(forward, backward):
        torch.testing.assert_close(v, -w, rtol=1e-12, atol=1e-14)
    u, v = forward
    assert (u.diff(dim=1) + v.diff(dim=0)).abs().max() < 1e-14


def test_transport_controls_conserve_the_analytic_disk():
    result = run(8, duration=.125)
    area = math.pi * .15**2
    assert result["grid_disk_area_m2"] == pytest.approx(area, abs=1e-14)
    for row in result["methods"].values():
        assert [s["time_s"] for s in row["samples"]] == [.03125, .0625, .09375, .125]
        assert row["samples"][-1]["peak_area_drift_m2"] < 1e-14
        assert 0 < row["relative_return_error"] < 2


def test_material_contour_moves_with_published_velocity_and_preserves_streamlines():
    import numpy as np
    from scripts.hysing_vortex_reference import material_contour

    case = single_vortex_case()
    start = material_contour(case, 0., 64)
    tiny = 1.e-6
    drift = (material_contour(case, tiny, 64)-start)/tiny
    u, v = case.velocity(*torch.tensor(start.T), 0.)
    np.testing.assert_allclose(drift, np.stack([u, v], axis=1), atol=4e-6)
    at_two = material_contour(case, 2., 64)
    invariant = lambda points: np.sin(math.pi*points).prod(axis=1)
    np.testing.assert_allclose(invariant(at_two), invariant(start), atol=2e-11, rtol=0)
    np.testing.assert_array_equal(at_two, material_contour(case, 6., 64))
    np.testing.assert_array_equal(start, material_contour(case, 8., 64))


def test_contour_output_uses_exact_disk_at_return():
    result = run(8, duration=.125, methods=("split_plic",), reference_vertices=128)
    checks = result["material_contour_refinement"]
    assert all(0 < row["doubled_vertex_difference_m2"] < 2e-4 for row in checks)
    assert all(abs(row["polygon_area_m2"]-row["grid_area_m2"]) < 1e-14 for row in checks)
    observations = result["methods"]["split_plic"]["samples"]
    assert observations[-1]["shape_error_m2"] == observations[-1]["distance_to_initial_m2"]
    assert observations[0]["shape_error_m2"] != observations[0]["distance_to_initial_m2"]


def test_courant_refinement_retains_quarter_times():
    nominal = run(8, duration=1., methods=("split_plic",))
    fine = run(8, duration=1., methods=("split_plic",), max_courant=.125)
    assert nominal["actual_courant"] == .25 and fine["actual_courant"] == .125
    assert fine["steps"] == 2 * nominal["steps"]
    times = [row["time_s"] for row in fine["methods"]["split_plic"]["samples"]]
    assert times == [.25, .5, .75, 1.]
    with pytest.raises(ValueError, match="max_courant"):
        run(8, max_courant=0.)


def test_split_face_profiles_retain_the_disk_area_and_use_distinct_fluxes():
    methods = ("split_plic", "split_plic_halves", "split_plic_linear")
    result = run(12, duration=1., methods=methods, reference_vertices=256)
    errors = []
    for name in methods:
        samples = result["methods"][name]["samples"]
        assert samples[-1]["peak_area_drift_m2"] < 1.e-12
        assert samples[-1]["shape_error_m2"] == samples[-1]["distance_to_initial_m2"]
        errors.append(samples[1]["shape_error_m2"])
    assert min(abs(a - b) for i, a in enumerate(errors) for b in errors[:i]) > 1.e-8
