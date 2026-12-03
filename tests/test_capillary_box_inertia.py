import json
from pathlib import Path

import numpy as np
import pytest

from scripts.verify_capillary_box_inertia import measure, square_harmonics


@pytest.mark.parametrize("width", [4., 6.])
def test_annulus_and_independent_square_response(width):
    coarse, medium, fine = [measure(n, 8*n, width) for n in (8, 16, 32)]
    exact = fine["circular_exact_outer_inertia_ratio"]
    errors = [abs(r["circle"]["outer_inertia_ratio"][0] - exact) for r in (coarse, medium, fine)]
    assert errors[0] / errors[1] > 3.5 and errors[1] / errors[2] > 3.5
    assert abs(fine["square"]["cross_inertia_ratio"]) < 1e-10
    def periods(row):
        return np.asarray(row["square"]["period_over_unbounded"])
    extrapolated = (4 * periods(fine) - periods(medium)) / 3
    fit = square_harmonics(width, 12)
    np.testing.assert_allclose(extrapolated, fit["period_over_unbounded"], atol=3e-5, rtol=0)
    assert max(fit["max_wall_normal_speed"]) < 1e-9
    path = (Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/"
            "leg_hysing/capillary_square_added_mass.json")
    archived = next(r for r in json.loads(path.read_text()) if r["box_diameters"] == width)
    np.testing.assert_allclose(fit["period_over_unbounded"],
                               archived["harmonic_fits"][-1]["period_over_unbounded"], rtol=1e-11)
