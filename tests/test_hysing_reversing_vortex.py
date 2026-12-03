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
