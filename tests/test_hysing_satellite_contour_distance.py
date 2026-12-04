import numpy as np
import pytest

from scripts.verify_hysing_satellite_contour_distance import distances


def test_parallel_segments_with_uneven_source_sampling():
    source = np.array([[0.,0.],[.2,0.],[1.,0.]])
    target = [np.array([[0.,.125],[0.,.125],[1.,.125]])]
    row = distances(source,target,.014)
    assert row["arc_mean_mm"] == pytest.approx(125.)
    for key in ("minimum_interval_mm","directed_hausdorff_interval_mm"):
        lo, hi = row[key]
        assert lo <= 125. <= hi


def test_interior_extremum_between_two_disconnected_targets():
    source = np.array([[0.,0.],[1.,0.]])
    target = [np.array([[x,-1.],[x,1.]]) for x in (0.,1.)]
    row = distances(source,target,.013)
    lo, hi = row["directed_hausdorff_interval_mm"]
    assert lo <= 500. <= hi
    assert hi-lo <= 6.5
    assert row["minimum_interval_mm"][0] == pytest.approx(0.)
    assert abs(row["arc_mean_mm"]-250.) <= row["arc_mean_bound_mm"]


def test_interface_level_on_a_linear_liquid_fraction():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import interface_contours

    x = (torch.arange(8, dtype=torch.float64)+.5)/8
    alpha = x.repeat(4,1)
    for level in (.25,.5,.75):
        line, = interface_contours(alpha,1/8,1/4,level=level)
        np.testing.assert_allclose(line[:,0],level)
        if level == .5:
            default, = interface_contours(alpha,1/8,1/4)
            np.testing.assert_array_equal(line,default)
    for level in (0.,1.,float("nan")):
        with pytest.raises(ValueError):
            interface_contours(alpha,1/8,1/4,level=level)


def test_reference_closing_edge_counts_toward_source_and_target_perimeter():
    from scripts.verify_hysing_satellite_contour_distance import closed_outline

    # All square edges except the closing, left edge lie on the target.
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    loop = closed_outline(square)
    np.testing.assert_array_equal(closed_outline(loop),loop)
    missing_edge = distances(loop,[square],.01)
    assert missing_edge["arc_mean_mm"] == pytest.approx(62.5)
    lo, hi = missing_edge["directed_hausdorff_interval_mm"]
    assert lo <= 500. <= hi
    assert distances(loop,[loop],.01)["arc_mean_mm"] == pytest.approx(0.,abs=1e-10)
