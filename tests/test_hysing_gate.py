"""Tests for the Hysing rising-bubble verification leg."""

import math
import pytest

from tensorfvm.twophase_gap.hysing_gate import (
    HYSING_REF_UT,
    HYSING_REF_CIRCULARITY,
    HYSING_REF_YC,
    TERMINAL_VELOCITY_MAX,
    CIRCULARITY_MAX,
    MASS_DRIFT_MAX,
    CONVERGENCE_MAX,
    HysingCase,
    bubble_metrics,
    compute_terminal_velocity,
    convergence_order,
    run_hysing_leg,
)


class TestHysingConstants:
    """Reference values and gate thresholds are sane."""

    def test_ref_terminal_velocity(self):
        assert 0.2 < HYSING_REF_UT < 0.3

    def test_ref_circularity(self):
        assert 0.4 < HYSING_REF_CIRCULARITY < 0.5

    def test_ref_yc(self):
        assert 1.5 < HYSING_REF_YC < 2.5

    def test_gate_thresholds_positive(self):
        assert TERMINAL_VELOCITY_MAX > 0
        assert CIRCULARITY_MAX > 0
        assert MASS_DRIFT_MAX > 0
        assert CONVERGENCE_MAX > 0


class TestHysingCase:
    """HysingCase parameter computation."""

    def test_sigma(self):
        case = HysingCase()
        assert abs(case.sigma - 0.1) < 1e-12  # 1/Eo = 1/10

    def test_mu_liquid_positive(self):
        case = HysingCase()
        assert case.mu_liquid > 0

    def test_mu_gas_less_than_liquid(self):
        case = HysingCase()
        assert case.mu_gas < case.mu_liquid

    def test_rho_gas_less_than_liquid(self):
        case = HysingCase()
        assert case.rho_gas < 1.0  # liquid is 1.0

    def test_solve_config(self):
        case = HysingCase(cells_per_diameter=32)
        grid, tp = case.solve_config()
        # cells_per_diameter is a resolution: the Hysing box is 2d x 4d, so a
        # 32-cells-per-diameter grid is 64 x 128 (historic bug: nx = cpd).
        assert grid.nx == 64
        assert grid.ny == 128
        assert abs(grid.length / grid.nx - case.diameter / 32) < 1e-12
        assert tp.enabled is True
        assert tp.surface_tension is True
        assert tp.gravity == 1.0

    @pytest.mark.parametrize("cpd", [8, 16, 32])
    def test_bubble_spans_cells_per_diameter(self, cpd):
        case = HysingCase(cells_per_diameter=cpd)
        grid, _ = case.solve_config()
        alpha = case.initial_alpha(grid.nx, grid.ny, grid.length / grid.nx,
                                   grid.height / grid.ny)
        # cells crossed by the gas phase across the bubble's horizontal diameter
        dy = grid.height / grid.ny
        row = alpha[int(round(case.start_y / dy - 0.5)), :]
        span = float((row < 0.5).sum()) * (grid.length / grid.nx)
        assert abs(span - case.diameter) <= 2.0 * grid.length / grid.nx

    def test_bubble_clear_of_wall(self):
        case = HysingCase()
        # Hysing places the d=0.5 bubble at (0.5, 0.5) in [0,1]x[0,2] -> (1d, 1d)
        assert abs(case.start_y - 1.0) < 1e-12
        assert case.start_y - case.bubble_radius > 0.4

    def test_initial_alpha_shape(self):
        case = HysingCase(cells_per_diameter=16)
        grid, tp = case.solve_config()
        alpha = case.initial_alpha(grid.nx, grid.ny, grid.length / grid.nx,
                                   grid.height / grid.ny)
        assert alpha.shape == (grid.ny, grid.nx)
        # Bubble is gas (alpha=0), so some cells should be 0
        assert (alpha == 0.0).any()
        # Most cells are liquid (alpha=1)
        assert (alpha == 1.0).sum() > alpha.numel() * 0.5


class TestBubbleMetrics:
    """bubble_metrics function on synthetic fields."""

    def test_full_liquid(self):
        import torch
        alpha = torch.ones((10, 10), dtype=torch.float64)
        m = bubble_metrics(alpha, 0.1, 0.1)
        # bubble = 1 - alpha = 0 everywhere
        assert m["volume"] == 0.0
        assert m["circularity"] == 0.0

    def test_circular_blob(self):
        import torch
        # Create a roughly circular blob in the center
        alpha = torch.ones((20, 20), dtype=torch.float64)
        cx, cy = 10, 10
        r = 5
        for i in range(20):
            for j in range(20):
                if (i - cy) ** 2 + (j - cx) ** 2 < r ** 2:
                    alpha[i, j] = 0.0  # gas
        dx = dy = 0.1
        m = bubble_metrics(alpha, dx, dy)
        assert m["volume"] > 0
        # circularity close to 1; this blob is only ~5 cells in radius, and the
        # marching-squares contour is exact for a smooth field but carries a few
        # per-cent discretisation wobble for a binary one (see _interface_perimeter)
        assert 0.9 < m["circularity"] <= 1.06

    def test_metric_orientation_not_double_inverted(self):
        """A gas blob near the *top* must report a high yc.

        ``bubble_metrics`` takes the liquid fraction and inverts it itself; the
        historic caller passed ``1 - alpha`` which made the helper measure the
        *liquid* region, so a rising bubble appeared to sink (recorded FAIL:
        U_T = -0.022 vs 0.2342, circularity 5.62 > 1).
        """
        import torch
        alpha = torch.ones((20, 20), dtype=torch.float64)
        alpha[15:18, 8:12] = 0.0  # gas near the top
        m = bubble_metrics(alpha, 0.1, 0.1)
        assert m["yc"] > 1.5  # top half of the 2.0 domain
        in_liquid = bubble_metrics(1.0 - alpha, 0.1, 0.1)
        assert in_liquid["yc"] < 1.5  # double inversion puts the centroid low

    def test_analytic_disc_circularity(self):
        import numpy as np
        import torch

        n, h = 96, 1.0 / 32.0
        xs = (np.arange(n) + 0.5) * h
        a = np.ones((n, n))
        xc, yc, r = n * h / 2.0, n * h / 2.0, 0.75
        a[(xs[None, :] - xc) ** 2 + (xs[:, None] - yc) ** 2 < r ** 2] = 0.0
        m = bubble_metrics(torch.from_numpy(a), h, h)
        assert abs(m["circularity"] - 1.0) < 0.02
        assert abs(m["volume"] - math.pi * r ** 2) / (math.pi * r ** 2) < 0.03

    @pytest.mark.parametrize("aspect", [2., 4.])
    def test_ellipse_circularity(self, aspect, record_property):
        import numpy as np
        import torch
        from scipy.special import ellipe

        # Exact ellipse perimeter from the complete elliptic integral of
        # the second kind. An elongated bubble distinguishes Phi from Phi².
        a, b = .375, .375/aspect
        n = 256
        centers = (np.arange(n)+.5)/n-.5
        offsets = ((np.arange(8)+.5)/8-.5)/n
        gas = np.zeros((n, n))
        for ox in offsets:
            for oy in offsets:
                gas += ((centers[None, :]+ox)/a)**2 + ((centers[:, None]+oy)/b)**2 < 1.
        alpha = torch.from_numpy(1.-gas/len(offsets)**2)
        value = bubble_metrics(alpha, 1/n, 1/n)["circularity"]
        expected = 2*math.pi*math.sqrt(a*b)/(4*a*ellipe(1-(b/a)**2))
        record_property("measured", value)
        record_property("analytic", expected)
        assert abs(value-expected) < .003

    def test_gas_weighted_rise_from_staggered_velocity(self):
        import torch

        # Gas volumes 1, 1/2 and 1/4 have signed centre speeds -1, 4 and 3.
        alpha = torch.tensor([[0., .5], [.75, 1.]])
        velocity = torch.tensor([[-3., 2.], [1., 6.], [5., 20.]])
        result = bubble_metrics(alpha, .2, .3, vertical_face_velocity=velocity)
        assert result["rise_velocity"] == pytest.approx((-1.+.5*4+.25*3)/1.75)
        empty = bubble_metrics(torch.ones_like(alpha), .2, .3, vertical_face_velocity=velocity)
        assert empty["rise_velocity"] is None
        with pytest.raises(ValueError, match="shape"):
            bubble_metrics(alpha, .2, .3, vertical_face_velocity=velocity[:-1])

    def test_centroid_centered(self):
        import torch
        # Single cell bubble in the center
        alpha = torch.ones((5, 5), dtype=torch.float64)
        alpha[2, 2] = 0.0  # gas cell
        dx = dy = 1.0
        m = bubble_metrics(alpha, dx, dy)
        assert abs(m["xc"] - 2.5) < 0.5
        assert abs(m["yc"] - 2.5) < 0.5


class TestComputeTerminalVelocity:
    """Terminal velocity estimation from history."""

    def test_empty_history(self):
        assert compute_terminal_velocity([]) == 0.0

    def test_short_history(self):
        h = [{"time": 0.0, "yc": 0.0}, {"time": 1.0, "yc": 0.5}]
        assert compute_terminal_velocity(h) == 0.0  # < 4 points

    def test_constant_velocity(self):
        h = [
            {"time": 0.0, "yc": 0.0},
            {"time": 1.0, "yc": 0.2},
            {"time": 2.0, "yc": 0.4},
            {"time": 3.0, "yc": 0.6},
        ]
        ut = compute_terminal_velocity(h, window_frac=0.5)
        assert abs(ut - 0.2) < 0.01  # dy/dt = 0.2

    def test_accelerating(self):
        h = [
            {"time": 0.0, "yc": 0.0},
            {"time": 1.0, "yc": 0.1},
            {"time": 2.0, "yc": 0.3},
            {"time": 3.0, "yc": 0.6},
        ]
        ut = compute_terminal_velocity(h, window_frac=0.5)
        # Last window: t=2->3, dy=0.3, dt=1.0
        assert abs(ut - 0.3) < 0.01


class TestConvergenceOrder:
    """Observed order from two terminal velocities."""

    def test_first_order(self):
        # halving grid spacing halves the error
        assert abs(convergence_order(0.1, 0.05, ratio=2.0) - 1.0) < 0.01

    def test_second_order(self):
        assert abs(convergence_order(0.1, 0.025, ratio=2.0) - 2.0) < 0.01

    def test_zero_order(self):
        # no improvement
        assert convergence_order(0.1, 0.1, ratio=2.0) == 0.0


class TestHysingLegFast:
    """Fast integration test: very coarse grid, short time."""

    @pytest.mark.slow
    def test_run_hysing_leg_cpd16(self):
        """Run at cpd=16 for a short time to verify the pipeline works."""
        result = run_hysing_leg(cells_per_diameter=16, end_time=1.0)
        rec = result["record"]
        assert rec["case"] == "hysing"
        assert rec["cells_per_diameter"] == 16
        assert rec["steps"] > 0
        assert rec["diverged"] is False
        assert rec["terminal_velocity"] >= 0
        assert rec["peak_gas_rise_velocity"] == max(m["rise_velocity"] for m in result["history"])
        assert rec["min_circularity"] >= 0
        assert rec["worst_step_drift"] >= 0
        # Reference values are present
        assert rec["reference"]["terminal_velocity"] == HYSING_REF_UT
        assert rec["reference"]["min_circularity"] == HYSING_REF_CIRCULARITY


class TestConvergenceGateB4:
    """B4 must be a *relative change* gate, not an observed-order gate.

    Historic defect (m16901): the B4 gate compared the observed order
    ``log(U_c/U_f)/log 2`` against ``CONVERGENCE_MAX = 0.05`` with ``>=``.
    That is satisfied by any coarse->fine change above ~3.5 %, so the gate
    could not fail on the divergence it was written to catch.
    """

    @staticmethod
    def _legs(coarse_ut: float, fine_ut: float) -> dict:
        base = {
            "case": "hysing", "eotvos": 10.0, "morton": 1e-3,
            "end_time": 3.0, "min_circularity": 0.5,
            "worst_step_drift": 1e-8, "diverged": False, "steps": 10,
            "peak_velocity": fine_ut,
            "circularity_rel_error": 0.0,
            "terminal_velocity_rel_error": 0.0,
        }
        coarse = dict(base, cells_per_diameter=8, terminal_velocity=coarse_ut,
                      declared=False)
        fine = dict(base, cells_per_diameter=16, terminal_velocity=fine_ut,
                    declared=True)
        return {"hysing_8": coarse, "hysing_16": fine}

    @staticmethod
    def _gate(legs: dict, gid: str) -> dict:
        from tensorfvm.twophase_gap.campaign import evaluate_gates

        gates, _ = evaluate_gates(legs)
        return next(g for g in gates if g["id"] == gid)

    def test_b4_fails_on_a_20_percent_change(self):
        gate = self._gate(self._legs(coarse_ut=0.30, fine_ut=0.24), "B4")
        assert gate["metric"] == "hysing_convergence_change"
        assert gate["got"] == pytest.approx(0.25, rel=1e-6)  # |0.24-0.30|/0.24
        assert gate["passed"] is False

    def test_b4_passes_on_a_converged_pair(self):
        gate = self._gate(self._legs(coarse_ut=0.240, fine_ut=0.245), "B4")
        assert gate["got"] == pytest.approx(0.005 / 0.245, rel=1e-6)
        assert gate["passed"] is True

    def test_b4_not_run_without_a_declared_leg(self):
        legs = self._legs(coarse_ut=0.30, fine_ut=0.24)
        legs["hysing_16"]["declared"] = False
        gate = self._gate(legs, "B4")
        assert gate["got"] is None
        assert gate["passed"] is False
        assert gate["status"] == "not_run"



def test_interface_bounds_include_detached_component():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import interface_bounds, interface_geometry
    dx, dy = 0.025, 0.04
    x = (torch.arange(40, dtype=torch.float64) + 0.5) * dx
    y = (torch.arange(50, dtype=torch.float64)[:, None] + 0.5) * dy

    def rectangle(cx, cy, half_width, half_height):
        return torch.maximum((x - cx).abs() - half_width, (y - cy).abs() - half_height)

    distance = torch.minimum(rectangle(0.4, 1.3, 0.21, 0.27), rectangle(0.7, 0.4, 0.11, 0.13))
    geometry = interface_geometry((0.5 + distance).clamp(0., 1.), dx, dy)
    assert geometry["open_traces"] == 0
    # Marching squares rounds the four corners within one cell at each corner.
    assert geometry["closed_loop_areas_m2"] == pytest.approx([0.42*0.54, 0.22*0.26],
                                                              abs=4*dx*dy)
    bounds = interface_bounds((0.5 + distance).clamp(0., 1.), dx, dy)
    assert bounds == pytest.approx(dict(x_min=0.19, x_max=0.81, y_min=0.27, y_max=1.57), abs=1e-12)
    with pytest.raises(ValueError, match="no bubble interface"):
        interface_bounds(torch.ones_like(distance), dx, dy)


def test_skirt_inventory_includes_dispersed_gas_and_fractional_row():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import gas_inventory_below

    gas = torch.tensor([[0.25, 0.75], [0.125, 0.375], [1., 0.]], dtype=torch.float64)
    result = gas_inventory_below(1.-gas, dx=0.5, dy=0.25, cut=0.375)
    assert result["gas_below_cut_m2"] == pytest.approx(0.15625)
    assert result["gas_below_cut_in_gas_majority_cells_m2"] == pytest.approx(0.09375)
    assert result["peak_gas_fraction_below_cut"] == 0.75


def test_clipped_reference_area_of_concave_contour():
    from scripts.extract_hysing_shape_reference import area_below_cut

    # An inverted U leaves two unit squares below y=1.
    trace = [(0., 0.), (1., 0.), (1., 1.), (2., 1.), (2., 0.), (3., 0.), (3., 2.), (0., 2.)]
    for points in (trace, trace[::-1]):
        assert area_below_cut(points, 1.) == pytest.approx(2.)
        assert area_below_cut(points, 0.) == 0.
        assert area_below_cut(points, 3.) == pytest.approx(5.)



def test_disk_intersections_preserve_gas_area_on_rectangular_cells():
    import math
    import torch
    from tensorfvm.twophase_gap.hysing_gate import HysingCase

    case = HysingCase(domain_width=1., diameter=0.5, start_y=0.513)
    for nx, ny in [(16, 48), (32, 64), (64, 96)]:
        dx, dy = 1./nx, 2./ny
        gas = 1. - case.initial_alpha(nx, ny, dx, dy, subcell=None)
        assert float(gas.sum()) * dx * dy == pytest.approx(math.pi/16, abs=3e-15)
        assert float(gas.min()) >= 0. and float(gas.max()) <= 1.
    outside = HysingCase(domain_width=1., diameter=0.5, start_y=3.)
    assert torch.all(outside.initial_alpha(16, 32, 1./16, 1./16, subcell=None) == 1.)


def test_chord_closed_reference_counts_all_trace_lengths():
    from scripts.extract_hysing_shape_reference import measure

    # Two open digitized unit squares with a missing closing edge.
    report = measure("x1,y1,x2,y2\n0,0,2,0\n1,0,3,0\n1,1,3,1\n0,1,2,1\n")
    assert report["contour_length_m"] == pytest.approx(8.)
    assert report["circularity_at_initial_area"] == pytest.approx(math.pi/16.)


def test_raw_contour_length_on_anisotropic_grid_includes_open_traces():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import interface_geometry

    alpha = torch.tensor([[0., 0., 1., 1.]], dtype=torch.float64).repeat(6, 1)
    result = interface_geometry(alpha, dx=.1, dy=.2)
    assert result["open_traces"] == 1
    assert result["contour_length_m"] == pytest.approx(1.)
    assert result["circularity"] is None


def test_raw_closed_diamond_perimeter_and_circularity():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import interface_geometry

    radius = 2.
    i = torch.arange(-4, 5, dtype=torch.float64)
    alpha = (.5 + .25*(i.abs()[:, None] + i.abs()[None, :] - radius)).clamp(0., 1.)
    dx, dy = .2, .125
    perimeter = 4 * radius * math.hypot(dx, dy)
    result = interface_geometry(alpha, dx, dy)
    assert result["open_traces"] == 0
    assert result["contour_length_m"] == pytest.approx(perimeter)
    area = float((1.-alpha).sum())*dx*dy
    assert result["circularity"] == pytest.approx(2.*math.sqrt(math.pi*area)/perimeter)


def test_closed_gas_loops_exclude_liquid_holes():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import interface_geometry

    alpha = torch.ones((9, 9), dtype=torch.float64)
    alpha[1:8, 1:8] = 0.
    alpha[3:6, 3:6] = 1.
    result = interface_geometry(alpha, .125, .25)
    assert result["gas_loop_areas_m2"] == pytest.approx([48.5 * .125 * .25])
    assert result["liquid_loop_areas_m2"] == pytest.approx([8.5 * .125 * .25])


def test_reference_cell_averages_use_even_odd_area_and_union():
    from scripts.verify_hysing_reference_grid import cell_fractions
    import torch

    # The crossing is interior to the pixel. Its two lobes have total area
    # 1/2 although their signed polygon areas cancel. A duplicate outline
    # contributes gas only once. The second column touches the outer edge.
    bow = [(0., 0.), (1., 1.), (0., 1.), (1., 0.)]
    cells = cell_fractions([bow, bow[::-1]], 2, 2, 1., .5)
    torch.testing.assert_close(cells, torch.tensor([[.5, 0.], [.5, 0.]], dtype=cells.dtype))


def test_reference_cell_averages_clip_sloped_edge_on_rectangle():
    from scripts.verify_hysing_reference_grid import cell_fractions
    import torch

    triangle = [(0., 0.), (1., 0.), (0., .5)]
    cells = cell_fractions([triangle], 2, 2, .5, .25)
    torch.testing.assert_close(cells, torch.tensor([[1., .5], [.5, 0.]], dtype=cells.dtype))


def test_bidirectional_cut_transport_with_partial_gas_on_rectangular_cells():
    from tensorfvm.twophase_gap.hysing_gate import directional_cut_transport
    import torch

    # dx=.5, dt=.25, so the two streams carry .25 and .125 m² per step.
    v = torch.tensor([2., -1., 0.], dtype=torch.float64)
    gas = (v*.25/.125) * torch.tensor([.25, .75, 0.])
    result = directional_cut_transport(gas, v, .5, .125, .25)
    assert result == pytest.approx(dict(upward_gas_m2=.0625, downward_gas_m2=.09375,
                                        upward_mixture_m2=.25, downward_mixture_m2=.125))


@pytest.mark.parametrize("reconstruction", ["youngs", "elvira"])
def test_exact_integer_step_fragment_translation_and_return(reconstruction):
    from scripts.verify_hysing_fragment_translation import translate
    import torch

    # Detached components include mixed cells above and below the fixed cut.
    gas = torch.zeros((64, 32), dtype=torch.float64)
    gas[32:36, 10:16] = 1.
    gas[20:22, 21:24] = .75
    result = translate(gas, 1./32, reconstruction, 1.)
    for leg in ("outbound", "returned"):
        assert result[leg]["global_relative_l1"] < 1.e-12
        assert result[leg]["skirt_relative_l1"] < 1.e-12
        assert len(result[leg]["gas_loop_areas_m2"]) == 2


def test_vertical_shear_against_exact_rectangle_cut_area():
    from scripts.verify_hysing_fragment_shear import run

    # The rectangle straddles x=.5 symmetrically. Under finite shear its
    # upper and lower edges still straddle the cut throughout its width, so
    # the positive and negative changes in the below-cut area cancel.
    trace = [(0.375, .625), (.625, .625), (.625, 1.), (.375, 1.)]
    r = run([trace], 8, .5, "youngs")
    for leg in ("stretched", "returned"):
        assert r[leg]["exact_skirt_m2"] == pytest.approx(.25*(.8125-.625))
        assert abs(r[leg]["total_gas_error_m2"]) < 1.e-13


def test_matched_grid_overlap_distinguishes_misplacement_and_net_inventory():
    import torch
    from scripts.verify_hysing_reference_grid import fraction_overlap

    reference = torch.zeros((16, 4), dtype=torch.float64)
    gas = reference.clone()
    reference[4, 1] = gas[4, 2] = 1.
    reference[14, 1] = gas[14, 1] = .5
    r = fraction_overlap(gas, reference, .25, .0625)
    assert r["skirt"]["grid_jaccard"] == 0.
    assert r["skirt"]["excess_m2"] == r["skirt"]["missing_m2"] == .25*.0625
    assert r["full"]["grid_jaccard"] == .2
    assert r["full"]["l1_m2"] == 2.*.25*.0625
    empty = torch.zeros_like(gas)
    assert fraction_overlap(empty, empty, .25, .0625)["full"]["grid_jaccard"] == 1.


def test_late_drainage_pairs_mirrored_faces_in_physical_order():
    import torch
    from scripts.verify_hysing_late_drainage import outward_faces

    x = torch.arange(21., dtype=torch.float64).reshape(3,7)
    y = torch.arange(24., dtype=torch.float64).reshape(4,6)
    upper, centre = outward_faces(dict(gas_flux_x=x, gas_flux_y=y),
                                  slice(0,2), slice(0,2), slice(4,6))
    assert upper.tolist() == [[12.,13.],[17.,16.]]
    assert centre.tolist() == [[2.,9.],[-4.,-11.]]


def test_polygon_centroid_of_offcentre_asymmetric_gas_loop():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import interface_geometry

    # A horizontal three-cell strip plus a single cell immediately above its
    # left end. Exact polygon moments from the half-cell marching-square edges.
    alpha = torch.ones((6,8), dtype=torch.float64)
    alpha[2,2:5] = alpha[3,2] = 0.
    loop, = interface_geometry(alpha, .2, .125)["gas_loops"]
    reflected, = interface_geometry(alpha.flip((1,)), .2, .125)["gas_loops"]
    assert loop["area_m2"] == pytest.approx(3.5*.2*.125)
    assert loop["centroid_x_m"] == pytest.approx((271./84.)*.2)
    assert loop["centroid_y_m"] == pytest.approx((229./84.)*.125)
    assert reflected["centroid_x_m"] == pytest.approx(1.6-loop["centroid_x_m"])
    assert reflected["centroid_y_m"] == pytest.approx(loop["centroid_y_m"])


def test_late_drainage_bins_compare_equal_physical_widths_on_both_grids():
    from scripts.verify_hysing_late_drainage import report

    def window(outgoing, incoming):
        boundary = dict(outgoing_m2=[outgoing, outgoing], incoming_m2=[incoming, incoming])
        return dict(upper=boundary, centre_side=boundary)

    coarse = window([0., 1., 0., 2.], [1., 0., 0., 0.])
    fine = window([0., 0., 1., 1., 0., 0., 0., 2.], [4., 0., 0., 0., 0., 0., 0., 0.])
    finest = window([0.]*15+[5.], [0.]*16)
    data = report({16: dict(windows=[coarse]), 32: dict(windows=[fine]), 64: dict(windows=[finest])})
    for face in data["net_export_64_minus_32"].values():
        assert face["per_spatial_segment_m2"] == [8., -4., 0., 6.]
        assert face["per_time_window_m2"] == [10.]
    for face in data["fine_minus_coarse_net_export"].values():
        assert face["per_spatial_segment_m2"] == [-6., 2., 0., 0.]
        assert face["per_time_window_m2"] == [-4.]


def test_passive_replay_reproduces_coupled_phase_and_conserves_gas():
    from scripts.verify_hysing_velocity_replay import replay
    from scripts.verify_hysing_units import make_hysing_solver

    solver = make_hysing_solver(2, 8, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True)
    solver.step(solver.stable_time_step())
    start = solver.time
    initial = 1. - solver.alpha
    result = replay(solver, {"initial": initial}, end_s=start + 3.*solver.stable_time_step())
    assert result["steps"] >= 3
    assert result["start_s"] == start
    assert result["max_control_fraction_error"] == 0.
    for variant in result["variants"].values():
        assert variant["gas_m2"] == pytest.approx(float(initial.sum())*solver.dx*solver.dy, abs=5.e-14)


def test_terminal_observables_use_the_independent_sample_times():
    from scripts.verify_hysing_late_drainage import terminal_trajectory_errors

    snapshots = [dict(time_s=t, centroid_y_m=.5 + .2*t, rise_velocity_m_s=.1*t)
                 for t in (2.5, 2.9, 3.)]
    tp2d = terminal_trajectory_errors(snapshots)["TP2D"]
    assert tp2d["centroid_y_m"]["signed_error"] == pytest.approx(1.1 - 1.138)
    assert tp2d["rise_velocity_m_s"]["time_s"] == 2.999
    assert tp2d["rise_velocity_m_s"]["signed_error"] == pytest.approx(.2999 - .217)
    with pytest.raises(ValueError, match="outside"):
        terminal_trajectory_errors(snapshots[:2])


def test_initial_disk_control_distinguishes_net_area_from_local_cell_error():
    import math
    from scripts.compare_hysing_initialization import initial_disks

    r = initial_disks(16)
    assert r["integrated_area_m2"] == pytest.approx(math.pi/16., abs=2.e-15, rel=0.)
    assert r["sampled_area_m2"] == 0.197021484375
    assert r["l1_difference_m2"] > abs(r["sampled_area_m2"] - r["integrated_area_m2"])


@pytest.mark.parametrize("method", ["youngs", "elvira", "lvira", "height_quadratic", "height_clipped", "supplied"])
def test_subcell_centroid_and_linear_rise_speed_for_gas_layer(method):
    import torch
    from tensorfvm.twophase_gap.hysing_gate import bubble_metrics

    dx, dy = .4, .2
    # Gas fills the bottom row and the bottom quarter of the next row.
    liquid = torch.ones((5, 4), dtype=torch.float64)
    liquid[0] = 0.
    liquid[1] = .75
    y = dy*torch.arange(6, dtype=liquid.dtype)
    velocity = (1. - 3.*y[:, None]).expand(-1, 4)
    options = {"subcell_reconstruction": method}
    if method == "supplied":
        moment = liquid.new_zeros((*liquid.shape, 2))
        moment[1, :, 1] = .25*(.125 - .5)
        options = {"centered_gas_moments": moment}
    r = bubble_metrics(liquid, dx, dy, vertical_face_velocity=velocity,
                       compute_circularity=False, **options)
    assert r["volume"] == pytest.approx(1.6*.25)
    assert r["xc"] == pytest.approx(.8)
    assert r["yc"] == pytest.approx(.125)
    assert r["rise_velocity"] == pytest.approx(1.-3.*.125)


@pytest.mark.parametrize("method", ["height_quadratic", "height_clipped"])
def test_affine_mac_velocity_integrated_under_curved_gas_surface(method):
    import numpy as np
    import torch
    from tensorfvm.twophase_gap.hysing_gate import bubble_metrics

    # Localize the face velocity to the interior column with a complete stencil.
    dx, dy = .3, .17
    xi, weights = np.polynomial.legendre.leggauss(3)
    xi, weights = xi/2, weights/2
    gas = torch.zeros((7, 5), dtype=torch.float64)
    gas[:3] = 1.
    for column in range(5):
        x = xi + column - 2
        gas[3, column] = float(weights @ (.42 + .03*x + .04*x*x))
    velocity = torch.zeros((8, 5), dtype=gas.dtype)
    velocity[:, 2] = 2. * dy * torch.arange(8, dtype=gas.dtype)
    metrics = bubble_metrics(1. - gas, dx, dy, vertical_face_velocity=velocity,
                             compute_circularity=False, subcell_reconstruction=method)
    height = dy*(3.42 + .03*xi + .04*xi*xi)
    expected_flux = dx * (weights @ (height**2))
    assert metrics["rise_velocity"] * metrics["volume"] == pytest.approx(expected_flux, abs=1.e-14)


def test_vertical_moment_closure_and_rise_for_translating_planar_gas_layer():
    import torch
    from scripts.verify_hysing_centroid_transport import vertical_moment_change
    from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
    from tensorfvm.vof_plic import advect_plic

    ny, nx, dx, dy = 12, 5, .14, .1
    y = torch.arange(ny+1, dtype=torch.float64)*dy
    lo, hi = .225, .615
    gas = (y[1:].clamp_max(hi) - y[:-1].clamp_min(lo)).clamp_min(0.)/dy
    alpha = (1.-gas[:, None]).expand(ny, nx).clone().clamp(0., 1.)
    u, v = alpha.new_zeros(ny, nx+1), alpha.new_ones(ny+1, nx)
    v[[0,-1]] = 0.
    dt = .025
    ledger = {}
    after = advect_plic(alpha, u, v, dt, dx, dy, conservative_bounds=True,
                        split_compression=True, flux_ledger=ledger)
    yc = .5*(y[:-1]+y[1:])
    face, correction = vertical_moment_change(ledger, yc, dx, dy)
    exact_change = float(((alpha-after)*yc[:, None]).sum())*dx*dy
    assert face+correction == pytest.approx(exact_change, abs=2.e-15, rel=0.)
    for field, expected in ((alpha, .5*(lo+hi)), (after, .5*(lo+hi)+dt)):
        result = bubble_metrics(field, dx, dy, subcell_reconstruction="youngs",
                                compute_circularity=False, vertical_face_velocity=v)
        assert result["yc"] == pytest.approx(expected)
        assert result["rise_velocity"] == pytest.approx(1.)


def test_subcell_trajectory_comparison_uses_reference_times_without_clipping_solver_steps():
    from scripts.verify_hysing_subcell_observables import compare_window
    from scripts.verify_hysing_units import make_hysing_solver

    def solver():
        return make_hysing_solver(2, 8, "plic", mass_momentum=True,
                                  conservative_stress=True, harmonic_vertex=True)

    a, b = solver(), solver()
    dt = a.stable_time_step()
    curves = {"control": {"centroid_y_m": [[0., .5], [.2*dt, .5], [.8*dt, .5]]}}
    row, = compare_window(a, curves, dt, from_time=.5*dt)
    assert row["time_s"] == .8*dt
    assert row["bracket_s"] == [0., dt]
    row, = compare_window(b, curves, dt, from_time=.5*dt, dt_factor=.5)
    assert row["bracket_s"][0] == .5*dt
    assert row["bracket_s"][0] < row["time_s"] <= row["bracket_s"][1]
    with pytest.raises(ValueError, match="dt_factor"):
        compare_window(b, curves, dt, dt_factor=0.)


def test_two_fluid_box_potential_recovers_unbounded_circle_and_neutral_buoyancy():
    from scripts.hysing_initial_potential import acceleration

    for ratio in (.001, .1, 2.):
        result = acceleration(5000, ratio, .98, modes=4, layers=2)
        assert result["acceleration_m_s2"] == pytest.approx(.98*(1.-ratio)/(1.+ratio), rel=1.e-7)
    assert acceleration(2, 1., .98, modes=4, layers=2)["acceleration_m_s2"] == 0.
    box = acceleration(2, .001, .98, modes=12, layers=8)
    assert max(box[k] for k in ("max_interface_normal_residual", "max_interface_pressure_residual",
                                "max_wall_normal_residual")) < 1.e-4


def test_initial_buoyancy_against_box_potential_and_pressure_gauge():
    pytest.importorskip("pyamg")
    from scripts.verify_hysing_initial_buoyancy import acceleration, impulse

    target = acceleration(2, .001, .98, modes=12, layers=8)["acceleration_m_s2"]
    a = impulse(16, 2)
    b = impulse(16, 2, dt=.0005, pressure_form="reduced")
    assert a["gas_acceleration_m_s2"]["cell_centre"] == pytest.approx(target, rel=.01)
    assert a["gas_acceleration_m_s2"]["cell_centre"] == pytest.approx(b["gas_acceleration_m_s2"]["cell_centre"], abs=1.e-7)
    assert a["max_fraction_change"] == b["max_fraction_change"] == 0.
    neutral = impulse(8, 2, gas_density=1000.)
    assert abs(neutral["gas_acceleration_m_s2"]["cell_centre"]) < 1.e-8


def test_reference_intersection_resolves_opposite_and_oblique_subcell_gas():
    import torch
    from scripts.verify_hysing_geometric_overlap import common_with_reference

    # Gas occupies x>1.5 in the middle cell. The triangular target there
    # has vertices (1,1), (2,1), (1,2), so the shared corner area is 1/8.
    alpha = torch.tensor([[1., .5, 0.]]*3, dtype=torch.float64)
    triangle = [[(1.,1.),(2.,1.),(1.,2.)]]
    common = common_with_reference(alpha,1.,1.,triangle)
    assert float(common.sum()) == pytest.approx(.125, abs=1.e-15)
    left = [[(1.,1.),(1.5,1.),(1.5,2.),(1.,2.)]]
    assert float(common_with_reference(alpha,1.,1.,left).sum()) == 0.
    assert float(common_with_reference(alpha,1.,1.,left+triangle).sum()) == pytest.approx(.125)


def test_reference_intersection_preserves_even_odd_fill_on_rectangular_cells():
    import torch
    from scripts.verify_hysing_geometric_overlap import common_with_reference
    from scripts.verify_hysing_reference_grid import cell_fractions

    traces = [[(.21,.05),(1.61,.91),(.21,.91),(1.61,.05)]]
    alpha = torch.zeros((5, 7), dtype=torch.float64)
    result = common_with_reference(alpha,.3,.2,traces)
    torch.testing.assert_close(result,cell_fractions(traces,7,5,.3,.2),rtol=0.,atol=2.e-14)


def test_reference_pair_overlap_clips_to_the_physical_skirt(monkeypatch):
    from scripts import verify_hysing_geometric_overlap as overlap

    a = [[(.1,.5),(.5,.5),(.5,1.),(.1,1.)]]
    b = [[(.3,.75),(.7,.75),(.7,1.),(.3,1.)]]
    monkeypatch.setattr(overlap, "reference_traces", lambda _: [
        ("A", {"source":"first"}, a), ("B", {"source":"second"}, b)])
    row, = overlap.reference_pair_overlaps(None)
    assert row["full"]["common_m2"] == pytest.approx(.05)
    assert row["skirt"]["common_m2"] == pytest.approx(.2*(.8125-.75))
    assert row["full"]["geometric_jaccard"] == pytest.approx(.05/(.2+.1-.05))


def test_gas_occupancy_distinguishes_same_area_distributed_across_cells():
    import torch
    from scripts.verify_hysing_geometric_overlap import gas_occupancy

    pure = gas_occupancy(torch.tensor([[1., 0., 0., 0.]]))
    spread = gas_occupancy(torch.full((1, 4), .25))
    assert pure["equivalent_full_cells"] == spread["equivalent_full_cells"] == 1.
    assert pure["effective_occupied_cells"] == 1.
    assert spread["effective_occupied_cells"] == 4.
    assert pure["gas_share_in_majority_cells"] == 1.
    assert spread["gas_share_in_majority_cells"] == 0.
    assert gas_occupancy(torch.zeros((1, 4)))["gas_share_in_majority_cells"] is None


def test_late_drainage_time_refinement_rejects_invalid_factors():
    from scripts.verify_hysing_late_drainage import drainage

    for value in (0., -.5, 1.01, float("nan")):
        with pytest.raises(ValueError, match="late dt factor"):
            drainage(None, None, dt_factor=value)


@pytest.mark.parametrize("switch,expected_methods", [
    (2., ["youngs", "youngs", "youngs", "elvira"]),
    (2.5, ["youngs", "youngs", "youngs", "youngs"]),
])
@pytest.mark.parametrize("curvature_start", [1.5, 2.5])
def test_late_reconstruction_switch_keeps_the_existing_integration_times(monkeypatch, switch, expected_methods, curvature_start):
    from scripts import verify_hysing_late_drainage as benchmark

    visits = []
    monkeypatch.setattr(benchmark, "window", lambda solver, end, *, dt_factor:
                        visits.append((end, solver.tp.plic_reconstruction, solver.tp.csf_curvature, dt_factor)))
    monkeypatch.setattr(benchmark, "reference_fields", lambda checkout, n: {})
    monkeypatch.setattr(benchmark, "drainage", lambda solver, fields, dt:
                        dict(reconstruction=solver.tp.plic_reconstruction, curvature=solver.tp.csf_curvature))
    result = benchmark.run(8, None, "facet_normal", "elvira", reconstruction_start_s=switch, curvature_start_s=curvature_start, dt_factor=.5)
    ends = (1., 1.5, 2., 2.5)
    expected_curvatures = ["divergence" if t <= curvature_start else "facet_normal" for t in ends]
    assert visits == list(zip(ends, expected_methods, expected_curvatures, [.5]*len(ends)))
    assert result["curvature_start_s"] == curvature_start
    assert result["reconstruction"] == "elvira"
    assert result["curvature"] == "facet_normal"
    assert result["reconstruction_start_s"] == switch


@pytest.mark.parametrize(("key", "changed"), [("viscous_theta", .5), ("implicit_viscous_stress", True), ("flux_corrected_momentum", True), ("momentum_start_s", 2.), ("dt_factor", .5), ("late_dt_factor", .5), ("feedback_dt_factor", .5), ("curvature_start_s", 2.), ("reconstruction_start_s", 2.), ("directional_momentum", True), ("plic_gravity", True)])
def test_paired_initialization_rejects_different_late_transport_settings(key, changed):
    from scripts.compare_hysing_initialization import compare

    control = dict(exact_disc=False, pressure_preconditioner="amg", late_curvature="divergence",
                   late_reconstruction="elvira", snapshots=[{"time_s":3.}])
    variant = dict(control, exact_disc=True)
    variant[key] = changed
    with pytest.raises(ValueError, match="only the initial disk"):
        compare({16:control}, {16:variant})


def test_directed_polyline_distance_uses_segment_interiors_and_arc_weights():
    import numpy as np
    from scripts.verify_hysing_contour_distance import directed_distance

    target = [np.array([[0., 0.], [2., 0.]])]
    traces = [np.array([[.2, 1.], [.2, 1.], [1.2, 1.]]), np.array([[0., 3.], [2., 3.]])]
    result = directed_distance(traces, target, .07)
    assert abs(result["mean_m"]-7./3.) < 1.e-12
    assert result["maximum_m"] == 3.
    # On a vertical segment intersecting the target, the true distance
    # increases linearly to one at the tip.
    ramp = directed_distance([np.array([[1., 0.], [1., 1.]])], target, .08)
    assert abs(ramp["mean_m"]-.5) < 1.e-12
    assert ramp["maximum_m"] < 1. <= ramp["maximum_upper_m"]+1.e-14
    assert ramp["maximum_upper_m"]-ramp["maximum_m"] <= .04


def test_satellite_footprint_intersects_partial_cells_in_physical_area():
    from scripts.verify_hysing_geometric_overlap import footprint_occupancy
    import torch

    # Liquid below y = 0.28 m. The footprint spans 0.23 to 0.43 m.
    dy, dx = .1, .125
    y = torch.arange(8, dtype=torch.float64) * dy
    alpha = ((.28 - y) / dy).clamp(0., 1.)[:, None].expand(8, 8)
    trace = [(.22, .23), (.78, .23), (.78, .43), (.22, .43)]
    result = footprint_occupancy(alpha, dx, dy, trace)
    assert result["footprint_m2"] == pytest.approx(.56 * .20)
    assert result["gas_m2"] == pytest.approx(.56 * .15)
    assert result["occupied_fraction"] == pytest.approx(.75)


def test_case_one_rise_and_centroid_at_independent_sample_times():
    pytest.importorskip("pyamg")
    from scripts.verify_hysing_units import make_hysing_solver
    from scripts.verify_hysing_subcell_observables import compare_window

    with pytest.raises(ValueError, match="Hysing case"):
        make_hysing_solver(3, 8, "plic")

    # Hysing et al. samples transcribed in the pinned Lethe case 1 benchmark.
    reference = {"H": {"centroid_y_m": [(.49894, .554469)],
                       "rise_velocity_m_s": [(.49537, .196094)]}}
    solver = make_hysing_solver(1, 8, "plic", mass_momentum=True, harmonic_vertex=True,
                                conservative_stress=True, pressure_preconditioner="amg")
    rows = compare_window(solver, reference, .5)
    assert len(rows) == 2
    for row in rows:
        assert row["bracket_s"][0] <= row["time_s"] <= row["bracket_s"][1]
        limit = .004 if row["observable"] == "centroid_y_m" else .008
        assert abs(row["signed_errors"]["cell_centre"]) < limit


def test_public_hysing_trajectory_at_rest_and_at_an_existing_endpoint():
    from tensorfvm.twophase_gap import compare_hysing_trajectory, make_hysing_solver

    solver = make_hysing_solver(1, 8, "plic")
    assert (solver.tp.rho_gas, solver.tp.mu_gas, solver.tp.sigma) == (100., 1., 24.5)
    for current in (0., 3.):
        solver.time = current
        curves = {"control": {"centroid_y_m": [(current, .5)],
                              "rise_velocity_m_s": [(current, 0.)]}}
        rows = compare_hysing_trajectory(solver, curves, end=current, from_time=current)
        assert len(rows) == 2 and solver.time == current
        for row in rows:
            assert row["bracket_s"] == [current, current]
            assert abs(row["signed_errors"]["cell_centre"]) < 1.e-14
    scaled = make_hysing_solver(2, 8, "plic", bubble_units=True)
    assert scaled.tp.gravity == pytest.approx(1.)
    assert scaled.tp.rho_gas == pytest.approx(.001)
    assert scaled.tp.sigma == pytest.approx(.008)
    with pytest.raises(ValueError, match="cells per diameter"):
        make_hysing_solver(2, 0, "plic")


def test_featflow_segment_pairs_recover_separate_contours_and_areas():
    from scripts.verify_hysing_featflow import closed_traces, contour_area
    import numpy as np

    # Shuffle and reverse edges of two disjoint closed triangles.
    points = np.array([[0.,0.],[2.,0.], [4.,2.],[4.,0.], [0.,1.],[0.,0.],
                       [5.,0.],[4.,2.], [2.,0.],[0.,1.], [4.,0.],[5.,0.]])
    traces = closed_traces(points)
    assert [len(line) for line in traces] == [3,3]
    assert [contour_area(line) for line in traces] == pytest.approx([1.,1.])
    with pytest.raises(ValueError, match="two incident"):
        closed_traces(points[:-2])


def test_featflow_extrema_use_the_three_second_horizon():
    import numpy as np
    from scripts.verify_hysing_featflow import extrema

    history = np.array([[0., .2, 1., .5, 0.],
                        [1., .2, .8, .7, .3],
                        [2., .2, .6, .9, .2],
                        [4., .2, .4, 1.3, .24]])
    result = extrema(history, 2)
    assert result["centroid_at_3s_m"] == pytest.approx(1.1)
    assert result["minimum_circularity"] == pytest.approx(.5)
    assert result["sampled_minimum_time_s"] == 3.
    assert result["sampled_speed_peaks"][0]["time_s"] == 1.
    assert result["sampled_speed_peaks"][1]["rise_velocity_m_s"] == pytest.approx(.22)


def test_material_marker_mass_inside_a_reference_polygon_and_skirt_cut():
    import numpy as np
    from scripts.verify_hysing_material_transport import marker_region_overlaps

    # The upper marker lies in the polygon above the skirt cut.
    points = np.array([[.3,.65], [.1,.6], [.3,.9]])
    weights = np.array([.005, .02, .006])
    meshes = {(2,1): (points, weights, None)}
    rectangle = [[(.25,.5),(.5,.5),(.5,1.),(.25,1.)]]
    r = marker_region_overlaps(meshes, [("analytic", {"source":"rectangle"}, rectangle)])["analytic"]
    assert r["reference_skirt_m2"] == pytest.approx(.25*(.8125-.5))
    row, = r["runs"]
    assert row["material_skirt_m2"] == pytest.approx(.025)
    assert row["material_inside_reference_m2"] == pytest.approx(.005)
    assert row["fraction_of_material_skirt_inside"] == pytest.approx(.2)


def test_featflow_reference_grid_separates_polygon_and_field_circularity():
    from scripts.verify_hysing_featflow import reference_grid_observations

    square = [(0.25, 0.75), (0.75, 0.75), (0.75, 1.25), (0.25, 1.25)]
    result = reference_grid_observations([square], 8)
    measured = result["grid_observation"]
    # The cell-centred contour cuts diagonally across the four square corners.
    h = 0.5 / 8
    expected_length = 2.0 - 4.0 * h * (1.0 - 1.0 / 2**0.5)
    assert measured["area_m2"] == pytest.approx(0.25)
    assert measured["perimeter_m"] == pytest.approx(expected_length)
    assert result["polygon_perimeter_m"] == pytest.approx(2.0)
    assert measured["contours"] == result["polygon_contours"] == 1
    assert result["circularity_bias"] > 0


def test_satellite_centres_use_signed_offsets_and_exclude_the_parent():
    from scripts.verify_hysing_featflow import polygon_gas_loop, satellite_offsets

    triangle = [(0.125, 0.5), (0.25, 0.5), (0.125, 0.875)]
    left = polygon_gas_loop(triangle[::-1])
    assert left["centroid_x_m"] == pytest.approx(1 / 6)
    assert left["centroid_y_m"] == pytest.approx(.625)
    assert left["area_m2"] == pytest.approx(.125 * .375 / 2)
    parent = dict(left, area_m2=1., centroid_x_m=.49)
    right = dict(left, centroid_x_m=.75)
    moved = dict(left, centroid_x_m=.20, centroid_y_m=.60, area_m2=.01)
    tiny = dict(left, area_m2=.001)
    rows = satellite_offsets([left, right, parent], [tiny, moved, parent])
    assert rows["left"]["dx_m"] == pytest.approx(.20 - 1 / 6)
    assert rows["left"]["dy_m"] == pytest.approx(-.025)
    assert rows["left"]["area_ratio"] == pytest.approx(.01 / left["area_m2"])
    assert rows["right"]["numerical"] is None


def test_matched_satellite_observation_has_zero_offset_for_the_reference_field(monkeypatch):
    from scripts import verify_hysing_featflow as featflow
    from scripts.verify_hysing_reference_grid import cell_fractions

    def square(x, y, size):
        return [(x, y), (x+size, y), (x+size, y+size), (x, y+size)]

    polygons = [square(.35, .9, .3), square(.14, .6, .1), square(.76, .61, .1)]
    monkeypatch.setattr(featflow, "records", lambda *args: iter([("TP2D", None, polygons, {})]))
    h = .5/16
    reference = cell_fractions(polygons, 32, 64, h, h)
    loops = featflow.interface_geometry(1.-reference, h, h)["gas_loops"]
    result = featflow.compare_satellite_centres(None, {"16": [dict(time_s=3., numerical_gas_loops=loops)]})
    for row in result["matched_grid_offsets"]["16"].values():
        assert row["dx_m"] == row["dy_m"] == 0.
        assert row["area_ratio"] == 1.
    assert result["reference_grid_offsets"]["16"]["left"]["area_ratio"] < 1.


def test_satellite_mean_mac_velocity_integrates_oblique_polygon_across_rectangular_cells():
    import numpy as np
    from scripts.verify_hysing_satellite_motion import mean_mac_velocity

    dx, dy = .12, .09
    nx, ny = 9, 11
    u = np.broadcast_to(1. + 2.*np.arange(nx+1)*dx, (ny, nx+1))
    v = np.broadcast_to((-.5 + 3.*np.arange(ny+1)*dy)[:, None], (ny+1, nx))
    triangle = [(.08, .18), (.91, .27), (.46, .83)]
    velocity = mean_mac_velocity(triangle, u, v, dx, dy)
    cx, cy = np.mean(triangle, axis=0)
    assert velocity["mean_u_m_s"] == pytest.approx(1.+2.*cx, abs=2.e-14)
    assert velocity["mean_v_m_s"] == pytest.approx(-.5+3.*cy, abs=2.e-14)


def test_satellite_motion_interval_requires_unique_loop_on_each_side():
    from scripts.verify_hysing_satellite_motion import transport_intervals

    loop = dict(centroid_x_m=.12, centroid_y_m=.4, mean_u_m_s=.2, mean_v_m_s=-.1, area_m2=.001)
    moved = dict(loop, centroid_x_m=.14, centroid_y_m=.39)
    samples = [dict(time_s=0., detached=[loop]), dict(time_s=.1, detached=[moved]),
               dict(time_s=.2, detached=[loop, moved])]
    (interval,) = transport_intervals(samples)
    assert interval["side"] == "left"
    assert interval["residual_x_m"] == pytest.approx(0., abs=1.e-15)
    assert interval["residual_y_m"] == pytest.approx(0., abs=1.e-15)


def test_terminal_episode_restarts_after_fragment_merger():
    from scripts.verify_hysing_satellite_history import terminal_episode

    ref = dict(centroid_x_m=.2, centroid_y_m=.6, area_m2=.01)
    early = dict(ref, area_m2=.02)
    small = dict(ref, centroid_y_m=.55, area_m2=.002)
    samples = [dict(time_s=t, detached=loops) for t, loops in
               [(2., [early]), (2.25, [early, small]), (2.5, [small]), (3., [ref])]]
    row = terminal_episode(samples, "left", ref)
    assert row["first_visible_s"] == 2.
    assert row["start_s"] == 2.5
    assert row["start_area_ratio"] == pytest.approx(.2)
    assert row["peak_s"] == 3.
    assert row["dy_m"] == pytest.approx(.05)
    assert terminal_episode(samples[:-2], "left", ref)["terminal_samples"] == 0


def test_component_inventory_conserves_area_and_separates_diagonal_contacts():
    import torch
    from scripts.verify_hysing_component_mass import component_inventory, detached_summary

    gas = torch.tensor([[1.,0.,0.],[0.,.25,0.],[0.,0.,.1]], dtype=torch.float64)
    for neighbours, counts in ((4,(3,2)), (8,(1,1))):
        rows = component_inventory(1.-gas, .2, .3, (.05,.2), neighbours)
        for row, count in zip(rows, counts):
            assert len(row["components"]) == count
            included = sum(c["area_m2"] for c in row["components"])
            assert included+row["excluded_gas_m2"] == pytest.approx(1.35*.06)
            budget = detached_summary(row, [])
            assert budget["total_m2"] == pytest.approx(1.35*.06)
            assert budget["detached_m2"] == pytest.approx(included-row["components"][0]["area_m2"])
        assert rows[-1]["excluded_gas_m2"] == pytest.approx(.1*.06)


def test_reference_components_preserve_two_aligned_square_areas(monkeypatch):
    from scripts import verify_hysing_component_mass as mass
    from pathlib import Path
    import numpy as np

    parent = np.array([[.125,.25],[.375,.25],[.375,.5],[.125,.5]])
    satellite = np.array([[.625,.25],[.75,.25],[.75,.375],[.625,.375]])
    monkeypatch.setattr(mass, "records", lambda root, case: [("squares", None, [parent,satellite], {})])
    group = mass.reference_inventory(Path("."), 8)["groups"]["squares"]
    assert group["native_contours"] == 2
    for row in group["budgets"]:
        assert row["count"] == 2
        assert row["parent_m2"] == pytest.approx(.25**2)
        assert row["detached_m2"] == pytest.approx(.125**2)


def test_detached_balance_accounts_for_threshold_loss_and_bridge_to_parent():
    import torch
    from scripts.verify_hysing_detached_balance import balance, detached_masks

    gas = torch.tensor([[1.,0.,.4,.4]], dtype=torch.float64)
    after = torch.tensor([[1.,.2,.2,.4]], dtype=torch.float64)
    zeros = torch.zeros_like(gas)
    flux = torch.tensor([[0.,0.,-.2,0.,0.]], dtype=gas.dtype)
    ledger = dict(gas_flux_x=flux, gas_flux_y=zeros.repeat(2,1),
                  gas_compression=zeros, gas_bounds_change=zeros)
    levels = (.1,.3)
    old_masks, new_masks = [detached_masks(field,levels) for field in (gas,after)]
    terms = balance(gas,after,old_masks,new_masks,ledger,.5)
    assert terms["x_transport_m2"].tolist() == pytest.approx([-.1,-.1])
    assert terms["departed_m2"].tolist() == pytest.approx([-.3,-.1])
    assert terms["change_m2"].tolist() == pytest.approx([-.4,-.2])
    assert terms["residual_m2"].abs().max() < 1.e-15


def test_reconstructed_face_contacts_keep_diagonal_gas_squares_separate():
    import torch
    from scripts.verify_hysing_plic_components import inventory

    gas = torch.tensor([[1.,1.,0.],[0.,0.,1.]], dtype=torch.float64)
    for row in inventory(1.-gas,.25,(0.,.01)):
        assert row["count"] == 2
        assert row["detached_m2"] == pytest.approx(.25**2)
        assert row["parent_m2"] == pytest.approx(2*.25**2)
        assert row["total_m2"] == pytest.approx(3*.25**2)


def test_polygon_aperture_intersects_one_sided_face_limits():
    import numpy as np
    from scripts.verify_hysing_reference_grid import polygon_face_apertures

    # Both polygons end on y=.5. Their one-sided traces overlap for 1/8 m.
    lower = [(0.,.25),(.375,.25),(.375,.5),(0.,.5)]
    upper = [(.25,.5),(.75,.5),(.75,1.),(.25,1.)]
    x, y = polygon_face_apertures([lower,upper],2,2,.5,.5)
    np.testing.assert_allclose(y, [[.25,0.]])
    np.testing.assert_allclose(x, [[0.],[1.]])
    _, edge_only = polygon_face_apertures([lower],2,2,.5,.5)
    assert np.max(edge_only) == 0.


def test_native_polygon_subcell_moments_for_offcentre_rectangle():
    from scripts.verify_hysing_reference_grid import polygon_cell_moments

    rectangle = [[(.125,.25),(.375,.25),(.375,.5),(.125,.5)]]
    f,m = polygon_cell_moments(rectangle,2,2,.5,.5)
    assert float(f[0,0]) == pytest.approx(.25)
    assert m[0,0].tolist() == pytest.approx([0.,.0625])
    assert float(m[1:].abs().sum()) == 0.


def test_frozen_mac_characteristics_cross_cells_at_exact_affine_times():
    import numpy as np
    from scripts.verify_hysing_mac_characteristics import characteristic_step

    u = np.tile([.5,1.,2.,2.],(3,1))
    v = np.zeros((4,3))
    time = 2*np.log(1./.75)+np.log(2.)+.25
    observed = characteristic_step([[.5,1.5]],u,v,1.,1.,time)
    np.testing.assert_allclose(observed,[[2.5,1.5]],atol=1.e-14,rtol=0.)
    # Forward then backward in the same autonomous field returns the marker.
    np.testing.assert_allclose(characteristic_step(observed,-u,-v,1.,1.,time),[[.5,1.5]],atol=1.e-14,rtol=0.)


def test_frozen_mac_characteristics_resolve_oblique_strain_and_stagnation():
    import numpy as np
    from scripts.verify_hysing_mac_characteristics import characteristic_step

    u = np.tile(np.arange(6),(5,1))
    v = -np.tile(np.arange(6)[:,None],(1,5))
    points = np.array([[.75,3.25],[1.,2.],[0.,0.]])
    end = characteristic_step(points,u,v,1.,1.,.75)
    np.testing.assert_allclose(end,points*np.exp([.75,-.75]),atol=2.e-15,rtol=0.)


def test_characteristic_circulation_flags_only_the_unresolved_marker():
    import numpy as np
    from scripts.verify_hysing_mac_characteristics import characteristic_step

    u = np.array([[1.,1.,1.],[-1.,-1.,-1.]])
    v = np.array([[-1.,1.],[-1.,1.],[-1.,1.]])
    p = np.array([[1.-1.e-8,1.-1.e-8],[.5,.5]])
    with pytest.raises(ArithmeticError,match="corner"):
        characteristic_step(p,u,v,1.,1.,.1)
    flags = np.zeros(2,dtype=bool)
    end = characteristic_step(p,u,v,1.,1.,.1,unresolved=flags)
    assert flags.tolist() == [True,False]
    np.testing.assert_allclose(end[1],[.6,.4])


@pytest.mark.parametrize("axis", [0,1])
def test_native_swept_faces_recover_triangular_opposed_streams(axis):
    import numpy as np
    from scripts.verify_hysing_native_moment_flux import native_flux

    rectangle = [[(0.,0.),(2.,0.),(2.,2.),(0.,2.)]]
    edges = np.tile([-.5,.5],(2,3,1))
    if axis==0:
        edges=edges.transpose(1,0,2)
    flux=native_flux(rectangle,edges,1.,axis)
    for sign,k in ((1,0),(-1,1)):
        np.testing.assert_allclose(flux[k,...,0],.125)
        np.testing.assert_allclose(flux[k,...,1:],sign/24.)


def test_unsplit_moment_trial_preserves_constant_phase_in_closed_mac_curl():
    import torch
    from scripts.verify_hysing_moment_step import trial

    f=torch.ones((4,5),dtype=torch.float64)
    m=torch.zeros((*f.shape,2),dtype=f.dtype)
    psi=torch.zeros((5,6),dtype=f.dtype)
    psi[2,2]=.15
    u,v=psi.diff(dim=0),-psi.diff(dim=1)
    new,updated=trial(f,m,u,v,.1,1.)
    torch.testing.assert_close(new,f,atol=1.e-14,rtol=0.)
    torch.testing.assert_close(updated,m,atol=1.e-14,rtol=0.)


def test_shared_phase_limiter_bounds_donor_and_receiver_and_scales_tangent_flux():
    import torch
    from scripts.verify_hysing_moment_step import limit_fluxes

    f=torch.tensor([[.1,.8,.99]],dtype=torch.float64)
    high=f.new_tensor([[0.,.25,.15,0.]])
    tangent=.3*high
    _,flux,first,_=limit_fluxes(f,[(1,high,tangent,torch.zeros_like(high))])[0]
    torch.testing.assert_close(flux,f.new_tensor([[0.,.1,.01,0.]]))
    torch.testing.assert_close(first,.3*flux)
    after=f-flux.diff(dim=1)
    torch.testing.assert_close(after,f.new_tensor([[0.,.89,1.]]))
    assert float(after.sum())==pytest.approx(float(f.sum()))


def test_time_centred_phase_velocity_source_translates_a_boundary_strip():
    import torch
    from scripts.verify_hysing_moment_step import trial

    f=torch.tensor([[0.,.5,0.,0.]],dtype=torch.float64)
    m=torch.zeros((*f.shape,2),dtype=f.dtype)
    m[0,1,0]=.125
    u=f.new_tensor([[0.,1.,1.,1.,0.]])
    v=f.new_zeros((2,4))
    _,_,(new,centred)=trial(f,m,u,v,.2,1.,compare_limiter=True)
    torch.testing.assert_close(new,f.new_tensor([[0.,.3,.2,0.]]),atol=2e-15,rtol=0.)
    torch.testing.assert_close(centred[...,0],f.new_tensor([[0.,.105,-.08,0.]]),atol=2e-15,rtol=0.)
    assert float(centred[...,1].abs().max()) < 2.e-15


def test_fixed_area_moment_projection_and_conservative_block_repair():
    import numpy as np
    import torch
    from scripts.hysing_moment_repair import aggregate_state, project_moments, repair
    from tensorfvm.vof_plic import cut_centered_moments, moment_aligned_normal

    f=torch.tensor([.1,.4,.8],dtype=torch.float64)
    normal=torch.tensor([[-.3,-.7],[.8,-.2],[.5,.5]],dtype=f.dtype)
    boundary=cut_centered_moments(f,normal)
    outside=boundary-.03*normal
    np.testing.assert_allclose(project_moments(f.numpy(),outside.numpy()),boundary.numpy(),atol=3e-15)
    f=f.new_tensor([[.5,.5]])
    m=f.new_tensor([[[.14,.025],[-.02,.01]]])
    base,_,_=repair(f,m)
    fixed,_,pending=repair(f,m,closest=True)
    assert pending==0
    torch.testing.assert_close(fixed.sum((0,1)),m.sum((0,1)),atol=2e-14,rtol=0.)
    direction=moment_aligned_normal(f,fixed,torch.ones_like(m))
    assert torch.all(fixed.norm(dim=-1)<=cut_centered_moments(f,direction).norm(dim=-1)+2e-14)
    assert (fixed-m).square().sum() <= (base-m).square().sum()+1e-15
    _,feasible=aggregate_state(f.ravel(),f.new_tensor([.26,0.]))
    assert not feasible


def test_moment_repair_reports_impossible_pure_cell_sum():
    import torch
    from scripts.hysing_moment_repair import repair
    f=torch.tensor([[0.,1.]],dtype=torch.float64)
    m=f.new_tensor([[[.01,0.],[0.,0.]]])
    values,_,pending=repair(f,m,closest=True)
    assert pending==1
    torch.testing.assert_close(values,m)


def test_repaired_roundoff_boundary_can_be_reused_for_moment_flux():
    import torch
    from scripts.hysing_moment_repair import repair
    from tensorfvm.vof_plic import moment_face_transfers

    f=torch.full((1,2),.5,dtype=torch.float64)
    m=f.new_tensor([[[.125+1.8e-14,0.],[0.,0.]]])
    updated,_,pending=repair(f,m,closest=True)
    assert pending==0
    face=torch.full((1,3,2),.2,dtype=f.dtype)
    flux=moment_face_transfers(f,updated,face,axis=1,detect_bands=False)
    assert float(flux["positive"].max())>0.
    torch.testing.assert_close(updated.sum((0,1)),m.sum((0,1)),atol=2e-14,rtol=0.)


def test_weighted_marker_field_recovers_total_area_and_physical_first_moment():
    import numpy as np
    from scripts.verify_hysing_mac_characteristics import marker_fields

    points = np.array([[.125,.375],[.375,.25],[1.75,.875]])
    weights = np.array([.03,.07,.13])
    spacing = .5
    gas,moments = marker_fields(points,weights,(2,4),spacing)
    row,col = np.indices(gas.shape)
    centres = np.stack((col+.5,row+.5),axis=-1)
    np.testing.assert_allclose(gas.sum()*spacing**2,weights.sum())
    physical = ((centres*gas[...,None]+moments)*spacing**3).sum(axis=(0,1))
    np.testing.assert_allclose(physical,(points*weights[:,None]).sum(axis=0))


@pytest.mark.parametrize("component",[0,1])
def test_unsplit_dual_momentum_matches_independent_donor_balance(component):
    from scripts.verify_hysing_moment_feedback import dual_donor_increment
    import torch

    random=torch.Generator().manual_seed(191)
    def sample(shape):
        return torch.randn(shape,generator=random,dtype=torch.float64)
    ny,nx=4,6
    mx,my=.03*sample((ny,nx+1)),.03*sample((ny+1,nx))
    mx[:,[0,-1]]=0.
    my[[0,-1],:]=0.
    old_mass=2.+sample((ny,nx)).abs()
    new_mass=old_mass-mx.diff(dim=1)-my.diff(dim=0)
    field=sample(mx.shape if component==1 else my.shape)
    def dual(a):
        return .5*(a[:,:-1]+a[:,1:]) if component==1 else .5*(a[:-1]+a[1:])
    old,new=dual(old_mass),dual(new_mass)
    interior=field[:,1:-1] if component==1 else field[1:-1]
    change=dual_donor_increment(field,component,mx,my,new)
    expected=old*interior
    for j in range(old.shape[0]):
        for i in range(old.shape[1]):
            y,x=j+(component==0),i+(component==1)
            for axis,mass in enumerate((my,mx)):
                for side in (0,1):
                    fj,fi=j+side*(axis==0),i+side*(axis==1)
                    q=.5*(mass[fj,fi]+mass[fj+(component==0),fi+(component==1)])
                    offset=(side-1) if q>=0 else side
                    donor=field[min(max(y+offset*(axis==0),0),field.shape[0]-1),
                                min(max(x+offset*(axis==1),0),field.shape[1]-1)]
                    expected[j,i]+=(1-2*side)*q*donor
    torch.testing.assert_close(new*(interior+change),expected,atol=2e-15,rtol=2e-15)


@pytest.mark.parametrize("subcycles", [1, 3])
def test_coupled_moment_feedback_preserves_checkpoint_after_projection_failure(monkeypatch, subcycles):
    import torch
    from tensorfvm.twophase_gap import make_hysing_solver
    from scripts.verify_hysing_moment_feedback import FeedbackSolver, plic_moments

    solver=make_hysing_solver(2,8,"plic",solver_type=FeedbackSolver,mass_momentum=True)
    solver.mode="moments"
    solver.phase_subcycles=subcycles
    solver.moments=plic_moments(solver.alpha)
    psi=torch.zeros((solver.ny+1,solver.nx+1),dtype=solver.u.dtype)
    psi[solver.ny//4,solver.nx//4]=.01
    solver.u=psi.diff(dim=0)/solver.dy
    solver.v=-psi.diff(dim=1)/solver.dx
    before=solver.moments,solver.alpha,solver.plic_flux_ledger
    def fail_projection(*args):
        assert solver.moments is not before[0]
        divergence=solver.plic_flux_ledger["gas_flux_x"].diff(dim=1)+solver.plic_flux_ledger["gas_flux_y"].diff(dim=0)
        assert divergence.abs().max()>0.
        torch.testing.assert_close(solver.alpha-before[1],divergence)
        raise RuntimeError("stopped at projection")
    monkeypatch.setattr(solver,"_projection_pressure",fail_projection)
    with pytest.raises(RuntimeError,match="stopped at projection"):
        solver.step(.001)
    assert solver.moments is before[0] and solver.alpha is before[1] and solver.plic_flux_ledger is before[2]
    assert solver.time==0.


def test_corrected_dual_momentum_translates_smooth_profile_with_bounded_conservative_flux():
    import torch
    from scripts.verify_hysing_moment_feedback import dual_donor_increment

    ny,nx=24,32
    y,x=torch.meshgrid(torch.arange(ny+1,dtype=torch.float64),torch.arange(nx,dtype=torch.float64),indexing="ij")
    def bump(x,y):
        radius=((x-16.)/6.)**2+((y-12.)/5.)**2
        return (1.-radius).clamp_min(0.)**3
    v=bump(x,y)
    centre=v[1:-1]
    density=torch.ones_like(centre)
    mx=v.new_full((ny,nx+1),.22)
    my=v.new_full((ny+1,nx),-.15)
    donor=centre+dual_donor_increment(v,0,mx,my,density)
    corrected=centre+dual_donor_increment(v,0,mx,my,density,corrected=True)
    exact=bump(x-.22,y+.15)[1:-1]
    assert (corrected-exact).abs().sum() < (donor-exact).abs().sum()
    assert corrected.min()>=centre.min()-1.e-15 and corrected.max()<=centre.max()+1.e-15
    torch.testing.assert_close(corrected.sum(),centre.sum(),atol=1.e-14,rtol=1.e-15)


def test_reference_error_floor_uses_coordinate_median_and_half_diameter():
    import torch
    from scripts.verify_hysing_reference_spread import spread

    fields={g:torch.tensor(x,dtype=torch.float64) for g,x in
            (("A",[0.,4.]),("B",[1.,1.]),("C",[3.,2.]))}
    result=spread(fields,.5)
    assert result["mean_l1_floor"]==1.
    assert result["worst_l1_lower_bound"]==1.25
    assert result["errors_to_coordinate_median"]=={"A":1.5,"B":.5,"C":1.}


def test_terminal_contour_backtrace_reverses_noncommuting_velocity_steps():
    import numpy as np
    from scripts.verify_hysing_reference_backtrace import follow

    u=np.zeros((3,5))
    v=np.zeros((4,4))
    shear=u.copy()
    shear[1]=.4
    history=[(u,v+.3,1.),(shear,v,1.)]
    points=np.array([[1.2,.9],[1.4,.4]])
    end,flags=follow(points,history,1.)
    np.testing.assert_allclose(end,[[1.6,1.2],[1.4,.7]])
    start,backflags=follow(end,history,1.,backward=True)
    np.testing.assert_allclose(start,points,atol=2e-15,rtol=0.)
    assert not flags.any() and not backflags.any()


def test_facet_csf_even_wall_reflects_normal_moment_and_preserves_input():
    import torch
    from tensorfvm.vof_plic import cut_centered_moments,reconstruct
    from tensorfvm.two_phase_vof import balanced_csf_face_forces

    row,col=torch.meshgrid(torch.arange(14,dtype=torch.float64),torch.arange(9,dtype=torch.float64),indexing="ij")
    alpha=(.5+.55*torch.sin(.43*col+.28*row)).clamp(0.,1.)
    normal,_=reconstruct(alpha)
    m=cut_centered_moments(alpha,normal)
    original=m.clone()
    mirrors=m.flip(1)*m.new_tensor([-1.,1.])
    wide=torch.cat((alpha.flip(1),alpha,alpha.flip(1)),dim=1)
    full=balanced_csf_face_forces(wide,.7,.04,.03,curvature="component_facet",
                                  phase_moments=torch.cat((mirrors,m,mirrors),dim=1))
    actual=balanced_csf_face_forces(alpha,.7,.04,.03,curvature="component_facet",
                                    right_angle_sidewalls=True,phase_moments=m)
    nx=alpha.shape[1]
    torch.testing.assert_close(actual[0],full[0][:,nx:2*nx-1])
    torch.testing.assert_close(actual[1],full[1][:,nx:2*nx])
    torch.testing.assert_close(original,m)


def test_moment_oriented_facet_curvature_resolves_off_grid_circle():
    from scripts.verify_facet_moment_curvature import run

    for aspect in (1.,1.5):
        data=run(32,1024,aspect)
        measures=data["methods"]
        assert data["relative_polygon_area_error"]<1.e-5
        assert measures["moments"]["weighted_relative_mae"]<.01
        assert measures["moments"]["weighted_relative_mae"]<measures["elvira"]["weighted_relative_mae"]


def test_moment_curvature_reduces_static_pressure_and_velocity_error():
    pytest.importorskip("pyamg")
    from scripts.verify_facet_moment_curvature import pressure_step

    measures=pressure_step(32,1024)["methods"]
    known,base,trial=(measures[name] for name in ("known","elvira","moments"))
    assert known["spurious_speed_m_s"]<1e-12
    assert trial["dt_s"]==base["dt_s"]
    assert trial["relative_jump_error"]<.2*base["relative_jump_error"]
    assert trial["spurious_speed_m_s"]<.1*base["spurious_speed_m_s"]


def test_direction_alignment_preserves_static_drop_accuracy_across_eight_steps():
    pytest.importorskip("pyamg")
    from scripts.verify_facet_moment_curvature import pressure_step

    data=pressure_step(32,1024,steps=8)
    base=data["methods"]["elvira"]
    aligned=data["methods"]["aligned"]
    assert data["steps"]==8 and data["end_s"]>0.
    for metric in ("relative_jump_error","spurious_speed_m_s","shape_l1_m2"):
        assert aligned[metric]<base[metric]


def test_opposed_moment_normals_recover_volume_fraction_curvature():
    import torch
    from tensorfvm.two_phase_curvature import facet_normal_curvature
    from tensorfvm.vof_plic import cut_centered_moments,reconstruct

    row,col=torch.meshgrid(torch.arange(16,dtype=torch.float64),torch.arange(20,dtype=torch.float64),indexing="ij")
    alpha=(.5+.7*torch.sin(.3*row+.6*col)).clamp(0.,1.)
    normal,_=reconstruct(alpha,method="elvira")
    opposed=-cut_centered_moments(alpha,normal)
    reference=facet_normal_curvature(alpha,.04,.06)
    observed=facet_normal_curvature(alpha,.04,.06,phase_moments=opposed,align_moment_normals=True)
    torch.testing.assert_close(observed,reference,atol=2.e-12,rtol=1.e-12)
    with pytest.raises(ValueError,match="requires phase moments"):
        facet_normal_curvature(alpha,.04,.06,align_moment_normals=True)


def test_analytic_ellipse_reference_and_compact_curvature_fit():
    import numpy as np
    from scripts.verify_ellipse_facet_curvature import ellipse_arcs,run

    _,length,turn=ellipse_arcs(64,(.28,.28),.37)
    np.testing.assert_allclose(length.sum(),2.*np.pi*.28,rtol=2.e-14)
    np.testing.assert_allclose(turn,length/.28,atol=1.e-14)
    report=run(64,4.,31.,2048)
    assert abs(report["integrated_turn_rad"]-2.*np.pi)<1.e-12
    assert report["methods"]["aligned_local"]["relative_l1"]<.6*report["methods"]["aligned"]["relative_l1"]


def test_facet_stresses_have_zero_resultant_and_correct_affine_work():
    import numpy as np
    from scripts.verify_ellipse_capillary_work import analytic_work,run

    np.testing.assert_allclose(analytic_work((.28,.28),.63,16),-np.pi*.28*np.eye(2),atol=1e-14)
    report=run(64,4.,31.)
    stress=report["methods"]["stress_aligned"]
    np.testing.assert_allclose(stress["net_force_per_sigma"],[0.,0.],atol=3e-14)
    assert abs(stress["torque_per_sigma_m"])<3e-14
    assert stress["relative_work_error"]<.01
    assert report["quadrature_change_m"]<1.e-10


def test_capillary_work_matching_keeps_separate_interfaces_and_skips_wall_contact():
    import numpy as np
    import torch
    from scripts.hysing_capillary_work import matched_forces
    from scripts.verify_ellipse_capillary_work import mac_work
    from tensorfvm.two_phase_vof import balanced_csf_face_forces,facet_surface_stress_forces
    from scripts.verify_hysing_reference_grid import polygon_cell_moments

    h=.025
    angle=np.arange(512)*2*np.pi/512
    boundary=np.stack((.095*np.cos(angle),.06*np.sin(angle)),axis=1)
    loops=[(boundary+centre).tolist() for centre in ((.29,.37),(.70,.61))]
    gas,m=polygon_cell_moments(loops,40,40,h,h)
    alpha=1.-gas
    base=balanced_csf_face_forces(alpha,1.,h,h,curvature="component_facet",phase_moments=-m,align_moment_normals=True)
    target=facet_surface_stress_forces(alpha,1.,h,h,phase_moments=-m,align_moment_normals=True)
    result=matched_forces(alpha,base,target,h,h)
    for region in (slice(None,20),slice(20,None)):
        measured=mac_work(*(f[:,region].numpy() for f in result),h)
        expected=mac_work(*(f[:,region].numpy() for f in target),h)
        for a,b in zip(measured,expected):
            np.testing.assert_allclose(a,b,atol=2.e-13,rtol=0.)
    # Move the first interface within the wall band and keep the second separate.
    alpha[:,:13]=alpha[:,12:13].clone()
    fixed=matched_forces(alpha,base,target,h,h)
    for before,after in zip(base,fixed):
        torch.testing.assert_close(after[:,:19],before[:,:19])


def test_block_moment_newton_projection_recovers_known_support_points_across_octants():
    import numpy as np
    import torch
    from scripts.hysing_moment_repair import aggregate_state,project_moments
    from tensorfvm.vof_plic import cut_centered_moments

    f=torch.tensor([0.,1e-9,.017,.131,.37,.5,.68,.976,1.],dtype=torch.float64)
    for angle in (-2.9,-1.58,-.74,-1e-8,.26,.78,1.4,1.91,3.12):
        outward=f.new_tensor([np.cos(angle),np.sin(angle)])
        boundary=cut_centered_moments(f,-outward.expand(len(f),2))
        distance=f.new_tensor([.01,.03,.001,.19,.12,0.,.07,.5,.09])
        external=boundary+distance[:,None]*outward
        projected=project_moments(f.numpy(),external.numpy())
        np.testing.assert_allclose(projected,boundary.numpy(),atol=5e-15,rtol=0.)
        wanted=.83*boundary
        obtained,ok=aggregate_state(f,wanted.sum(0))
        assert ok
        torch.testing.assert_close(obtained,wanted,rtol=2.e-13,atol=2.e-15)


def test_material_quadrupole_acceleration_matches_area_preserving_linear_strain():
    from types import SimpleNamespace
    import torch
    from scripts.verify_moment_drop_release import shape_acceleration, normal_acceleration_spectrum

    n,h,dt,rate=24,.05,.013,2.7
    u=dt*rate*((torch.arange(n+1,dtype=torch.float64)-.5*n)*h).expand(n,-1)
    v=-dt*rate*((torch.arange(n+1,dtype=torch.float64)-.5*n)*h)[:,None].expand(-1,n)
    solver=SimpleNamespace(nx=n,ny=n,dx=h,dy=h,u=u,v=v)
    a,b=.23,.17
    q=(a*a-b*b)/(a*a+b*b)
    assert abs(shape_acceleration(solver,a,b,dt,2048)-2.*rate*(1.-q*q))<2e-13
    spectrum = normal_acceleration_spectrum(solver, a, a, dt, rate*a, 2048)
    assert spectrum["modes"][1]["cosine"] == pytest.approx(1.)
    assert spectrum["nonquadrupole_rms"] < 1.e-14


def test_constant_sharp_jump_equals_discrete_pressure_gradient_at_half_fraction(monkeypatch):
    import torch
    from tensorfvm import two_phase_curvature
    from tensorfvm.two_phase_vof import sharp_facet_pressure_forces

    alpha=torch.tensor([[0.,.4,.5,.6,1.],[.8,.5,.1,.6,.4]],dtype=torch.float64)
    monkeypatch.setattr(two_phase_curvature,"facet_normal_curvature",lambda a,*args,**kw:torch.full_like(a,-2.))
    fx,fy=sharp_facet_pressure_forces(alpha,1.3,.2,.3)
    pressure=-2.6*torch.tensor([[0.,0.,.5,1.,1.],[1.,.5,0.,1.,0.]],dtype=alpha.dtype)
    torch.testing.assert_close(fx,pressure.diff(dim=1)/.2)
    torch.testing.assert_close(fy,pressure.diff(dim=0)/.3)


def test_drop_release_with_prescribed_ellipse_curvature_resolves_restoring_acceleration():
    pytest.importorskip("pyamg")
    from scripts.verify_moment_drop_release import run

    coarse=run(8,4,.04,models=["analytic","sharp_analytic"])
    refined=run(16,4,.04,models=["analytic","sharp_analytic"])
    for name,row in refined["methods"].items():
        assert row["acceleration_per_s2"]<0.
        assert abs(row["relative_signed_error"])<abs(coarse["methods"][name]["relative_signed_error"])
    assert abs(refined["methods"]["sharp_analytic"]["relative_signed_error"])<.1


@pytest.mark.parametrize("component,angle", [(0, -42.), (1, 31.)])
def test_unsplit_fct_oblique_material_transport(component, angle):
    from scripts.verify_unsplit_dual_transport import run

    for n in (24, 48):
        result = run(n, angle, 1000., component)
        schemes = result["methods"]
        unsplit = schemes["unsplit_fct"]
        error = unsplit["relative_mass_weighted_l1"]
        assert error < schemes["axis_corrected"]["relative_mass_weighted_l1"]
        assert unsplit["minimum"] >= -1.e-14
        assert unsplit["peak"] <= 1.
        assert abs(unsplit["relative_momentum_change"]) < 1.e-7
        if n == 24:
            coarse = error
        else:
            assert error < 0.6 * coarse


@pytest.mark.parametrize("directional", [False, True])
def test_unsplit_fct_in_two_phase_step(directional):
    import torch
    from tensorfvm.twophase_gap import make_hysing_solver

    solver = make_hysing_solver(2, 8, "plic", unsplit_momentum=True,
                                half_face_velocities=directional, directional_momentum=directional)
    assert solver.tp.momentum_advection_scheme == "plic_unsplit_fct"
    psi = torch.zeros((solver.ny + 1, solver.nx + 1), dtype=solver.u.dtype)
    psi[solver.ny // 4, solver.nx // 4] = .005
    solver.u = psi.diff(dim=0) / solver.dy
    solver.v = -psi.diff(dim=1) / solver.dx
    mass = solver.alpha.sum()
    for _ in range(2):
        solver.step(.001)
    assert solver.time == pytest.approx(.002)
    torch.testing.assert_close(solver.alpha.sum(), mass)
    assert torch.isfinite(solver.u).all() and torch.isfinite(solver.v).all()


def test_hysing_satellite_observation_brackets_after_reappearance():
    from scripts.compare_hysing_momentum_history import branch

    frames = []
    for i, present in enumerate((False, True, False, False, True, True)):
        sides = {"left": {"numerical": {} if present else None}, "right": {"numerical": None}}
        rows = [dict(threshold=threshold, satellites=sides) for threshold in (.1, .5)]
        frames.append(dict(time_s=i, methods={"control": rows}))
    run = dict(steps=5, start_s=0, end_s=5, paired_history=frames, methods={"control": {"errors": {}}})
    left, right = branch(run, "control")["observations"][:2]
    assert left["first_seen_s"] == [0, 1]
    assert left["final_episode_start_s"] == [3, 4]
    assert left["presence_episodes"] == 2
    assert right["final_episode_start_s"] is None
    with pytest.raises(ValueError, match="every accepted time step"):
        branch(dict(run, steps=4), "control")


def test_native_satellite_sampling_tracks_gas_through_an_unresolved_gap():
    from scripts.verify_hysing_satellite_sampling import sample

    def rectangle(x0, x1):
        return [(x0, .5), (x1, .5), (x1, .75), (x0, .75)]

    polygons = [rectangle(.375, .75), rectangle(.21875, .34375)]
    coarse = sample(polygons, 4, (.1,))[0]
    assert coarse["selected"] is None
    assert coarse["in_parent"] == pytest.approx(1.)
    fine = sample(polygons, 32, (.5,))[0]
    assert fine["in_selected"] == pytest.approx(1.)
    assert fine["selected"]["native_purity"] == pytest.approx(1.)
    assert fine["selected"]["area_m2"] == pytest.approx(.125 * .25)
    assert fine["selected"]["centroid_x_m"] == pytest.approx(.28125)


def test_capillary_mode_projection_recovers_rate_and_orthogonal_kinetic_energy():
    from types import SimpleNamespace
    import torch
    from scripts.verify_moment_drop_release import mode_energy, quadrupole_velocity
    from tensorfvm.vof_free_surface_verification import _mac_kinetic_energy

    n, radius = 96, .125
    s = SimpleNamespace(nx=n, ny=n, dx=1./n, dy=1./n, time=0.,
                        alpha=torch.zeros((n,n), dtype=torch.float64))
    s.rho_field = torch.ones_like(s.alpha)
    basis = quadrupole_velocity(s, radius)
    u, v = basis
    assert float((u.diff(dim=1)/s.dx + v.diff(dim=0)/s.dy).abs().max()) < 1.e-13
    # At unit deformation rate the unbounded equal-density kinetic
    # energy is pi*R^4/2. The finite box omits part of the exterior mode.
    norm = float(_mac_kinetic_energy(s, u, v))
    assert norm == pytest.approx(math.pi*radius**4/2., rel=.08)
    s.u, s.v = -.7*u + .02, -.7*v
    result = mode_energy(s, basis, 1.)
    assert result["deformation_rate_per_s"] == pytest.approx(-.7, abs=1.e-13)
    assert result["mode_over_initial_excess"] == pytest.approx(.7**2*norm)
    assert result["residual_over_initial_excess"] == pytest.approx(.5*.02**2)
    assert result["kinetic_over_initial_excess"] == pytest.approx(
        result["mode_over_initial_excess"] + result["residual_over_initial_excess"])


def test_reference_trajectory_rms_integrates_both_sets_of_knots():
    from scripts.verify_hysing_featflow import integrated_history_errors
    import numpy as np

    # A triangular reference peak occurs entirely between numerical observations.
    times = [2., 2.25, 3.]
    fields = ("area_m2", "circularity", "centroid_y_m", "rise_velocity_m_s")
    observations = [dict.fromkeys(fields, 1.) for t in times]
    reference = np.array([[2., 1., 1., 1., 1.],
                          [2.5, 1., 1., 1.2, 1.],
                          [3., 1., 1., 1., 1.]])
    result = integrated_history_errors(times, observations, {"control": reference})["control"]
    y = result["centroid_y_m"]
    assert y["rms"] == pytest.approx(.2/math.sqrt(3))
    assert y["signed_mean"] == pytest.approx(-.1)
    assert y["peak_time_s"] == 2.5
    assert y["terminal_signed"] == 0.
    assert result["rise_velocity_m_s"]["rms"] == 0.
    with pytest.raises(ValueError, match="reference interval"):
        integrated_history_errors([1., 2., 3.], observations, {"control": reference})


def test_reference_envelope_resolves_interior_crossings():
    import numpy as np
    from scripts.verify_hysing_featflow import (
        HISTORY_FIELDS, reference_envelope_errors, reference_trajectory_spread
    )

    t = [2., 3.]
    def table(values):
        return np.column_stack((t, *([values]*4)))
    refs = dict(rising=table([0.,1.]), falling=table([1.,0.]), constant=table([.5,.5]))
    obs = [dict.fromkeys(HISTORY_FIELDS,.75) for _ in t]
    result = reference_envelope_errors(t,obs,refs)["circularity"]
    assert result["within_reference_fraction"] == pytest.approx(.5)
    assert result["outside_rms"] == pytest.approx(math.sqrt(2.*.25**3/3.))
    assert result["peak_distance"] == pytest.approx(.25)
    assert result["peak_time_s"] == 2.5
    assert result["below_rms"] == 0.
    assert result["above_rms"] == pytest.approx(result["outside_rms"])
    ramp = [dict.fromkeys(HISTORY_FIELDS, v) for v in (0., 1.)]
    crossing = reference_envelope_errors(t, ramp, {"constant": refs["constant"]})["circularity"]
    for side in ("below", "above"):
        assert crossing[f"{side}_reference_fraction"] == pytest.approx(.5)
        assert crossing[f"{side}_rms"] == pytest.approx(math.sqrt(1/24))
    assert crossing["outside_rms"]**2 == pytest.approx(1/12)
    held_out = reference_trajectory_spread(refs, 2., 3.)
    assert held_out["constant"]["circularity"]["within_reference_fraction"] == pytest.approx(1.)



def test_published_zero_area_column_is_excluded_from_trajectory_reference():
    import numpy as np
    from scripts.verify_hysing_featflow import (
        HISTORY_FIELDS, integrated_history_errors, reference_envelope_errors, reference_trajectory_spread
    )

    times = [2., 3.]
    complete = np.ones((2,5))
    complete[:,0] = times
    missing = complete.copy()
    missing[:,1] = 0.
    refs = dict(TP2D=complete, MooNMD=missing)
    observed = [dict.fromkeys(HISTORY_FIELDS,1.) for _ in times]
    rows = integrated_history_errors(times, observed, refs)
    assert "area_m2" not in rows["MooNMD"]
    assert rows["MooNMD"]["centroid_y_m"]["rms"] == 0.
    assert reference_envelope_errors(times,observed,refs)["area_m2"]["reference_groups"] == ["TP2D"]
    assert "area_m2" not in reference_trajectory_spread(refs,2.,3.)["MooNMD"]


def test_exact_disk_moments_integrate_quadrants_and_off_centre_cut_cells():
    import numpy as np
    import torch
    from tensorfvm.vof_verification.geometry import circle_cell_moments
    from scripts.verify_hysing_reference_grid import polygon_cell_moments

    fraction, moments = circle_cell_moments(2,2,2.,2.,(1.,1.),1.)
    torch.testing.assert_close(fraction,torch.full_like(fraction,math.pi/4.))
    torch.testing.assert_close(moments[1,1],torch.full_like(moments[1,1],1./3.-math.pi/8.))
    for nx,ny in ((19,27),(27,19)):
        h,k=1./nx,1.2/ny
        x,y,r=.403,.577,.219
        fraction,moments=circle_cell_moments(nx,ny,1.,1.2,(x,y),r)
        theta=np.arange(8192)*2*np.pi/8192
        polygon=np.column_stack((x+r*np.cos(theta),y+r*np.sin(theta)))
        oracle_f,oracle_m=polygon_cell_moments([polygon],nx,ny,h,k)
        assert float((fraction-oracle_f).abs().max())<5.e-7
        assert float((moments-oracle_m).abs().max())<3.e-7
        xs=(torch.arange(nx,dtype=fraction.dtype)+.5)*h
        ys=(torch.arange(ny,dtype=fraction.dtype)+.5)*k
        assert float((fraction*xs+h*moments[...,0]).sum()*h*k) == pytest.approx(math.pi*r*r*x, abs=1.e-13)
        assert float((fraction*ys[:,None]+k*moments[...,1]).sum()*h*k) == pytest.approx(math.pi*r*r*y, abs=1.e-13)


def test_phase_summary_uses_common_published_window_from_rest():
    import numpy as np
    from scripts.verify_hysing_featflow import HISTORY_FIELDS,summarize_phase_trajectories

    def values(t):
        return dict.fromkeys(HISTORY_FIELDS, 1.+t)
    times = [0., .3, 1.]
    frames = [dict(time_s=t,bubble={"native":values(t)}) for t in times]
    tables = {}
    for group,start in (("one",0.),("two",.05),("three",.12)):
        t = np.array([start,.4,1.])
        tables[group] = np.column_stack((t,*([t+1.]*4)))
    methods={"native":{}}
    summarize_phase_trajectories(methods,frames,tables)
    assert methods["native"]["trajectory_interval_s"] == [.12,1.]
    with pytest.raises(ValueError, match="common reference interval"):
        summarize_phase_trajectories(methods, frames, tables, trajectory_start=.05)
    summarize_phase_trajectories(methods, frames, tables, trajectory_start=.23)
    assert methods["native"]["trajectory_interval_s"] == [.23,1.]
    summarize_phase_trajectories(methods, frames, tables, trajectory_start=.23, trajectory_end=.79)
    assert methods["native"]["trajectory_interval_s"] == [.23,.79]
    for invalid in (.23, 1.01):
        with pytest.raises(ValueError, match="trajectory end"):
            summarize_phase_trajectories(methods, frames, tables, trajectory_start=.23, trajectory_end=invalid)
    for data in methods["native"]["trajectory_errors"].values():
        assert data["centroid_y_m"]["rms"] < 1.e-15


def test_hysing_checkpoint_restores_projection_and_sweep_order(tmp_path):
    import torch
    from scripts import hysing_restart
    from scripts.verify_hysing_moment_feedback import FeedbackSolver
    from tensorfvm.twophase_gap import make_hysing_solver

    def solver():
        return make_hysing_solver(2,8,"plic",mass_momentum=True,solver_type=FeedbackSolver)
    first = solver()
    first.step(.001)
    path = hysing_restart.checkpoint_path(tmp_path,"warm",dict(cpd=8,target=.001))
    hysing_restart.write_checkpoint(path,hysing_restart.pack(first))
    second = solver()
    hysing_restart.restore(second,hysing_restart.read_checkpoint(path))
    for state in (first,second):
        state.step(.001)
    for name in ("alpha","u","v","p","_last_dp"):
        torch.testing.assert_close(getattr(first,name),getattr(second,name),atol=0.,rtol=0.)
    assert first._plic_sweeps == second._plic_sweeps
    assert first.time == second.time


def test_disk_fit_detects_shape_at_fixed_area_and_holds_out_first_moments():
    import numpy as np
    from scripts.verify_hysing_satellite_disk_fit import fit_disk
    from scripts.verify_hysing_reference_grid import polygon_cell_moments

    angle = np.arange(1024) * (2 * np.pi / 1024)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    centre = np.array([4.25, 4.125])
    for stretch in (1., 1.5):
        points = centre + unit * [1.2 * stretch, 1.2 / stretch]
        area, moments = polygon_cell_moments([points], 9, 9, 1., 1.)
        fit = fit_disk(area.numpy(), moments.numpy())
        if stretch == 1.:
            assert fit["relative_fraction_l1"] < 1.e-7
            assert fit["centred_moment_l1_cells"] < 1.e-7
            np.testing.assert_allclose(fit["centre_cells"], centre, atol=1.e-7)
        else:
            assert fit["relative_fraction_l1"] > .1
            assert fit["centred_moment_l1_cells"] > .02


def test_satellite_window_counts_subthreshold_mass_and_contaminating_parent_gas():
    import torch
    from scripts.verify_hysing_satellite_sampling import satellite_windows, window_inventory
    from scripts.verify_hysing_reference_grid import polygon_cell_moments

    satellite = [[.105,.105],[.125,.105],[.125,.125],[.105,.125]]
    parent = [[.14,.1],[.6,.1],[.6,.3],[.14,.3]]
    ref,_ = polygon_cell_moments([parent,satellite],32,32,1/32,1/32)
    windows = satellite_windows([parent,satellite], ref, 1/32)
    identical = window_inventory(ref, windows, 1/32)
    assert all(r["missing_m2"] == r["excess_m2"] == 0. for r in identical)
    assert identical[-1]["reference_gas_m2"] > identical[-1]["satellite_area_m2"]
    diluted = window_inventory(torch.zeros_like(ref)+.1, windows, 1/32)
    for row in diluted:
        assert row["gas_m2"] == pytest.approx(row["gas_below_half_fraction_m2"])
        assert row["gas_m2"]-row["reference_gas_m2"] == pytest.approx(row["excess_m2"]-row["missing_m2"])


def test_upwind_tangent_uses_same_convex_weights_as_limited_phase_mass():
    import torch
    from scripts.verify_hysing_moment_step import limit_fluxes

    f = torch.tensor([[.2, .98]], dtype=torch.float64)
    hi = f.new_tensor([[0., .1, 0.]])
    low = .1 * hi
    # The high-order cut has transverse centroid .3, the upwind donor .2.
    for reverse in (False, True):
        fraction = f.flip([1]) if reverse else f
        sign = -1. if reverse else 1.
        _, mass, tangent, _ = limit_fluxes(
            fraction, [(1, sign*hi, sign*.3*hi, sign*low)], {1: sign*.2*low}
        )[0]
        assert float(mass[0,1]) == pytest.approx(sign*.02)
        assert float(tangent[0,1]) == pytest.approx(sign*(.03/9+.002*8/9))


def test_window_distribution_distinguishes_dilution_displacement_and_empty_fields():
    import torch
    from scripts.verify_hysing_satellite_sampling import window_centroid, window_inventory

    h = .1
    area = torch.zeros((5,6),dtype=torch.float64)
    area[2,3] = .4
    m = area.new_zeros((*area.shape,2))
    m[2,3,0] = .04
    region = (slice(1,4),slice(2,6))
    centre = window_centroid(area[region],m[region],region,h)
    assert centre == pytest.approx([.36,.25])
    window = [(region,area[region],dict(reference_centroid_m=centre))]
    diluted, = window_inventory(.5*area,window,h,.5*m)
    assert diluted["normalized_total_variation"] == 0.
    assert diluted["centroid_offset_m"] == pytest.approx([0.,0.])
    moved, = window_inventory(area.roll(1,1),window,h,m.roll(1,1))
    assert moved["normalized_total_variation"] == pytest.approx(1.)
    assert moved["centroid_offset_m"] == pytest.approx([h,0.])
    empty, = window_inventory(area*0,window,h,m*0)
    assert empty["normalized_total_variation"] is None
    assert empty["centroid_offset_m"] is None


def test_window_flux_budget_tracks_all_four_faces_and_peak_storage():
    import torch
    from scripts.verify_hysing_satellite_sampling import summarize_window_fluxes, window_step_fluxes

    old=torch.full((5,7),.4,dtype=torch.float64)
    gy=old.new_zeros((6,7))
    gx=old.new_zeros((5,8))
    region=(slice(1,4),slice(2,5))
    gx[2,2],gx[3,5]=.2,.1
    gy[1,4],gy[4,2]=-.05,-.15
    ledger=dict(gas_flux_x=gx,gas_flux_y=gy)
    new=old-gx.diff(dim=1)-gy.diff(dim=0)
    windows=[(region,old[region],dict(side="left",margin_radii=1.))]
    frames=[]
    for t,gas,faces in [(0.,old,None),(.25,new,ledger),(.5,old,{k:-v for k,v in ledger.items()})]:
        rows=window_step_fluxes(gas,windows,.1,faces)
        frames.append(dict(time_s=t,window_fluxes={"moments":rows}))
    assert frames[1]["window_fluxes"]["moments"][0]["inward_m2"] == pytest.approx(
        dict(left=.002,right=-.001,bottom=-.0005,top=.0015))
    summary,=summarize_window_fluxes(frames,"moments")
    assert summary["peak_time_s"] == .25
    assert summary["peak_gas_m2"] == pytest.approx(.038)
    assert max(abs(x) for x in summary["inward_m2"].values()) == 0.
    assert summary["max_step_residual_m2"] < 1.e-15


@pytest.mark.parametrize("gradient", [((0.,1.),(0.,0.)), ((0.,-1.),(1.,0.)), ((.5,1.),(.25,-.5))])
@pytest.mark.parametrize("use_face_slopes", [False, True])
def test_affine_source_transports_global_centroid_with_coupled_trapezoid(gradient, use_face_slopes):
    import numpy as np
    import torch
    from scripts.verify_hysing_reference_grid import polygon_cell_moments
    from scripts.verify_hysing_moment_step import trial

    n=12
    points=np.array([[5.1,4.4],[7.5,5.2],[6.2,7.3]])
    f,m=polygon_cell_moments([points],n,n,1.,1.)
    edges=torch.arange(n+1,dtype=f.dtype)-6
    cell=.5*(edges[1:]+edges[:-1])
    x,y=torch.meshgrid(cell,cell,indexing="xy")
    g=torch.tensor(gradient,dtype=f.dtype)
    u=g[0,0]*edges[None,:]+g[0,1]*cell[:,None]
    v=g[1,0]*cell[None,:]+g[1,1]*edges[:,None]
    dt=.04
    _,_,(new,first)=trial(f,m,u,v,dt,1.,compare_limiter=True,affine_faces=use_face_slopes,affine_source=True)
    _,_,(face_only,_) = trial(f,m,u,v,dt,1.,compare_limiter=True,affine_faces=use_face_slopes)
    torch.testing.assert_close(face_only, new, rtol=0., atol=0.)
    coords=torch.stack([x,y],dim=-1)
    c0=(coords*f[...,None]+m).sum((0,1))/f.sum()
    c1=(coords*new[...,None]+first).sum((0,1))/new.sum()
    identity=torch.eye(2,dtype=f.dtype)
    expected=torch.linalg.solve(identity-.5*dt*g,(identity+.5*dt*g)@c0)
    torch.testing.assert_close(c1,expected,atol=1.e-13,rtol=0.)
    assert float(new.sum()-f.sum()) == pytest.approx(0.,abs=1.e-14)


def test_subcycled_moment_flux_matches_individual_frozen_velocity_steps():
    import torch
    from tensorfvm.twophase_gap import make_hysing_solver
    from scripts.verify_hysing_moment_feedback import FeedbackSolver, advance_phase_moments, plic_moments

    solver = make_hysing_solver(2, 8, "plic", solver_type=FeedbackSolver, mass_momentum=True)
    gas = 1. - solver.alpha
    initial = plic_moments(solver.alpha)
    psi = torch.zeros((solver.ny + 1, solver.nx + 1), dtype=solver.u.dtype)
    psi[solver.ny // 4, solver.nx // 4] = .01
    u, v = psi.diff(dim=0) / solver.dy, -psi.diff(dim=1) / solver.dx
    dt = .003
    expected, first = gas, initial
    fx, fy = torch.zeros_like(u), torch.zeros_like(v)
    for _ in range(3):
        expected, first, faces = advance_phase_moments(expected, first, u, v, dt / 3, solver.dx, 1)
        fx += faces[1]
        fy += faces[0]
    new, moments, total = advance_phase_moments(gas, initial, u, v, dt, solver.dx, 3)
    for actual, reference in ((new, expected), (moments, first), (total[1], fx), (total[0], fy)):
        torch.testing.assert_close(actual, reference, rtol=0., atol=0.)
    torch.testing.assert_close(new - gas, -fx.diff(dim=1) - fy.diff(dim=0), rtol=0., atol=1.e-14)


@pytest.mark.parametrize("target", [0., .25, .70, 1.05, 1.50])
def test_hysing_fixed_area_floor_matches_independent_linear_program(target):
    import numpy as np
    from scipy.optimize import linprog
    import torch
    from scripts.verify_hysing_reference_spread import fixed_area_floor

    values = np.array([[.1, .3, .9], [.2, .8, .5], [.7, .9, .4]])
    cell_area = .5
    # Unknowns are three gas fractions followed by the nine absolute deviations.
    gather = np.tile(np.eye(3), (3, 1))
    constraints = np.block([[gather, -np.eye(9)], [-gather, -np.eye(9)]])
    optimum = linprog(np.r_[np.zeros(3), np.full(9, cell_area / 3)],
                      A_ub=constraints, b_ub=np.r_[values.ravel(), -values.ravel()],
                      A_eq=[np.r_[np.full(3, cell_area), np.zeros(9)]], b_eq=[target],
                      bounds=[(0, 1)] * 3 + [(0, None)] * 9)
    assert optimum.success
    fields = {i: torch.from_numpy(v) for i, v in enumerate(values)}
    floor = fixed_area_floor(fields, cell_area, target)
    assert floor["mean_l1_floor_m2"] == pytest.approx(optimum.fun, abs=1.e-12)


def test_area_envelope_budget_matches_all_three_independent_l1_errors():
    import torch
    from scripts.verify_hysing_reference_spread import area_envelope_budget

    values = torch.tensor([[.2, .2, .8, 0], [.4, .8, .5, 0], [.1, .4, .2, 0]], dtype=torch.float64)
    field = torch.tensor([.05, .95, .7, 0], dtype=values.dtype)
    budget = area_envelope_budget(field, values.sort(dim=0).values, .25)
    assert budget["below_all_m2"] == pytest.approx(.05 * .25)
    assert budget["above_all_m2"] == pytest.approx(.15 * .25)
    assert budget["within_band_penalty_m2"] == pytest.approx((.1 + .4 + .2) * .25 / 3)
    assert budget["mean_l1_m2"] == pytest.approx(float((field - values).abs().sum(dim=1).mean()) * .25)


def test_height_error_splits_into_initial_rise_and_closure_on_unequal_grids():
    import numpy as np
    from scripts.verify_hysing_featflow import integrated_history_errors

    times = [0., 0.3, 1.]
    obs = [dict(area_m2=1., circularity=1., centroid_y_m=2+t*t+0.1*t,
                rise_velocity_m_s=2*t) for t in times]
    ref_t = np.array([0., 0.4, 0.8, 1.])
    ref = np.column_stack((ref_t, np.ones(4), np.ones(4), 1+ref_t, np.ones(4)))
    field = integrated_history_errors(times, obs, {"ref": ref})["ref"]["centroid_y_m"]
    balances = field["kinematic_balance"]
    assert balances["numerical"]["closure_residual_m"] == pytest.approx(0.1)
    assert balances["reference"]["closure_residual_m"] == pytest.approx(0.)
    assert sum(balances["numerical"][k] - balances["reference"][k]
               for k in balances["reference"]) == pytest.approx(field["terminal_signed"])


def test_drop_energy_bound_with_wall_contact_and_rectangular_cells():
    from types import SimpleNamespace
    import torch
    from scripts.verify_moment_drop_release import terminal_drop_energy

    alpha = torch.ones((5, 6), dtype=torch.float64)
    s = SimpleNamespace(alpha=alpha, dx=.2, dy=.3, tp=SimpleNamespace(sigma=2.),
                        rho_field=torch.ones_like(alpha), u=alpha.new_zeros(5, 7),
                        v=alpha.new_zeros(6, 6))
    alpha[2, 2] = 0.  # interior gas cell, circle has the minimum perimeter
    initial_perimeter = 2 * (.2 + .3)
    budget = terminal_drop_energy(s, initial_perimeter)
    assert budget["minimum_surface_energy_J_m"] == pytest.approx(4 * math.sqrt(math.pi * .06))
    assert budget["energy_creation_lower_bound_J_m"] < 0
    alpha[0, 3] = .5
    alpha[3, 0] = .75
    budget = terminal_drop_energy(s, initial_perimeter)
    assert budget["cut_length_upper_bound_m"] == pytest.approx(.5 * .2 + .25 * .3)
    assert budget["inner_cell_gas_area_m2"] == pytest.approx(.06)
    alpha.zero_()  # all gas, no fluid-fluid interface
    assert terminal_drop_energy(s, initial_perimeter)["minimum_surface_energy_J_m"] == 0.


def test_circular_drop_work_closes_and_survives_restart(tmp_path):
    from scripts.verify_moment_drop_release import run
    options = dict(full_cycle=True, models=["plic_variational"], step_work=True, checkpoint_dir=tmp_path)
    direct = run(4, 2, 0., **options)["methods"]["plic_variational"]
    resumed = run(4, 2, 0., **options)["methods"]["plic_variational"]
    assert direct == resumed
    assert len(direct["quadrupole_samples"]) == 24
    assert "period_relative_error" not in direct
    terms = direct["impulse_work"]
    final_energy = direct["terminal_energy_budget"]["kinetic_energy_J_m"]
    assert sum(terms[k] for k in ("capillary_J_m", "momentum_transport_J_m", "pressure_J_m")) == pytest.approx(
        final_energy, abs=1e-12)
    assert terms["max_step_closure_error_J_m"] < 1e-12


@pytest.mark.parametrize(("method", "weight"), [
    ("youngs", 1.), ("elvira", 1.), ("lvira", 1.), ("height_quadratic", 1.),
    ("height_clipped", 1.), ("youngs", .5), ("lvira", .25)])
def test_fraction_reconstructed_transport_uses_current_alpha_and_shared_face_fluxes(method, weight):
    import torch
    from tensorfvm.twophase_gap import make_hysing_solver
    from scripts.verify_hysing_moment_feedback import FeedbackSolver, advance_phase_moments, plic_moments

    solver = make_hysing_solver(2, 8, "plic", solver_type=FeedbackSolver, mass_momentum=True)
    solver.mode = "moments"
    solver.reconstruct_transport_moments = True
    solver.donor_normal_method = method
    solver.reconstruction_weight = weight
    solver.u[:, 1:-1] = .01
    dt = .05 * solver.dx
    gas = 1. - solver.alpha
    restored = plic_moments(solver.alpha, method=method)
    solver.moments = torch.zeros_like(restored)
    combined = weight * restored + (1. - weight) * solver.moments
    expected, first, flux = advance_phase_moments(gas, combined, solver.u, solver.v, dt, solver.dx, 1)
    solver.plic_flux_ledger = {}
    solver._advect_vof(dt)
    torch.testing.assert_close(1. - solver.alpha, expected)
    torch.testing.assert_close(solver.moments, first)
    torch.testing.assert_close(solver.plic_flux_ledger["gas_flux_x"], flux[1])
    torch.testing.assert_close(solver.plic_flux_ledger["gas_flux_y"], flux[0])
    torch.testing.assert_close(expected.sum(), gas.sum())


@pytest.mark.parametrize("factor", [0., -1., 1.1, float("nan")])
def test_feedback_step_factor_rejects_invalid_values_before_warm_start(factor):
    from scripts.verify_hysing_moment_feedback import run

    with pytest.raises(ValueError, match="time-step factor"):
        run(None, 8, 2., feedback_dt_factor=factor)


def test_feedback_time_refinement_keeps_physical_controls_and_warm_start():
    from scripts.compare_hysing_feedback_steps import compare

    method = dict(errors={}, reference_envelope={}, gas_area_delta_m2=0., peak_divergence_per_s=0.)
    branches = ("plic_donor", "moments", "reconstructed_moments")
    def frame(time, speed):
        observation = dict(area_m2=.2, circularity=.9, centroid_y_m=1., rise_velocity_m_s=speed)
        return {"time_s": time, "bubble": dict.fromkeys(branches, observation)}
    times = [frame(2., 0.), frame(3., 0.)]
    old = dict(cpd=8, start_s=2., end_s=3., steps=1, paired_history=times,
               methods=dict.fromkeys(("plic_donor", "moments", "reconstructed_moments"), method))
    new = dict(old, steps=2, feedback_dt_factor=.5, donor_volume_fit=None,
               paired_history=[times[0], frame(2.5, 1.), times[1]])
    result = compare([new, old])
    assert [r["feedback_dt_factor"] for r in result["runs"]] == [1., .5]
    speed = result["successive_trajectory_differences"][0]["methods"]["moments"]["rise_velocity_m_s"]
    assert speed["rms"] == pytest.approx(3**-.5)
    assert speed["signed_mean"] == -.5
    assert speed["peak_time_s"] == 2.5
    with pytest.raises(ValueError, match="physical settings"):
        compare([old, dict(new, cpd=16)])
    with pytest.raises(ValueError, match="warm-start"):
        compare([old, dict(new, paired_history=[{"time_s": 2.}, *new["paired_history"][1:]])])


def test_contour_height_alignment_recovers_fractional_cell_translation():
    import numpy as np
    from scripts.verify_hysing_height_alignment import aligned_error
    from scripts.verify_hysing_reference_grid import polygon_cell_moments

    # Independent exact rectangle centroid. The translated horizontal edges
    # each lie inside a cell and neither shift is an integer cell width.
    bounds = np.array([[.12, .18], [.39, .18], [.39, .57], [.12, .57]])
    h = .1
    ref, _ = polygon_cell_moments([bounds], 6, 9, h, h)
    gas, moment = polygon_cell_moments([bounds + [0., .071]], 6, 9, h, h)
    row = aligned_error(gas, moment, h, [bounds], ref, (.18+.57)/2)
    assert row["vertical_shift_m"] == pytest.approx(.071, abs=1.e-14)
    assert row["raw_l1_m2"] == pytest.approx(2*.27*.071)
    assert row["aligned_l1_m2"] < 1.e-14


def test_physical_donor_relaxation_agrees_for_subdivided_frozen_interval():
    import copy
    import math
    import torch
    from tensorfvm.twophase_gap import make_hysing_solver
    from scripts.verify_hysing_moment_feedback import FeedbackSolver, plic_moments

    solver = make_hysing_solver(2, 8, "plic", solver_type=FeedbackSolver, mass_momentum=True)
    solver.mode = "moments"
    solver.reconstruct_transport_moments = True
    solver.donor_relaxation_time_s = .025
    target = plic_moments(solver.alpha)
    assert target.abs().max() > 0.
    solver.moments = torch.zeros_like(target)
    initial = solver.alpha.clone()
    for steps in ((.02,), (.003, .007, .01)):
        branch = copy.deepcopy(solver)
        branch.plic_flux_ledger = {}
        for dt in steps:
            branch._advect_vof(dt)
        torch.testing.assert_close(branch.alpha, initial, atol=1.e-14, rtol=0.)
        torch.testing.assert_close(branch.moments, (1 - math.exp(-.8))*target, atol=1.e-13, rtol=0.)

def test_horizontal_slice_budget_separates_volume_and_lateral_placement():
    import torch
    from scripts.verify_hysing_height_alignment import horizontal_slice_budget

    # Row one moves gas sideways. Row two both loses and redistributes gas.
    reference = torch.tensor([[1., 0., 0.], [1., .5, 0.]], dtype=torch.float64)
    gas = torch.tensor([[0., 0., 1.], [.25, 1., 0.]], dtype=torch.float64)
    budget = horizontal_slice_budget(gas, reference, .125)
    assert budget["row_area_mismatch_m2"] == pytest.approx(.25 * .125)
    assert budget["lateral_placement_m2"] == pytest.approx(3. * .125)
    assert sum(budget.values()) == pytest.approx(.125 * float((gas - reference).abs().sum()))


def test_row_inventory_and_lateral_penalties_match_constrained_linear_programs():
    import numpy as np
    import torch
    from scipy.optimize import linprog
    from scripts.verify_hysing_reference_spread import row_constrained_area_budget

    refs = np.array([[[.1, .2], [.7, .6]], [[.3, .1], [.6, .9]], [[.0, .4], [.5, .8]]])
    field = np.array([[.9, .0], [.1, .5]])
    cell_area = .25
    ordered = torch.from_numpy(np.sort(refs, axis=0))
    result = row_constrained_area_budget(torch.from_numpy(field), ordered, cell_area)
    gather = np.tile(np.eye(4), (3, 1))
    inequalities = np.block([[gather, -np.eye(12)], [-gather, -np.eye(12)]])
    for constraints, key in ((np.ones((1, 4)), "fixed_total_floor_m2"),
                             (np.repeat(np.eye(2), 2, axis=1), "fixed_rows_floor_m2")):
        equalities = np.pad(constraints, ((0, 0), (0, 12)))
        lp = linprog(np.r_[np.zeros(4), np.full(12, cell_area / 3)],
                     A_ub=inequalities, b_ub=np.r_[refs.ravel(), -refs.ravel()],
                     A_eq=equalities, b_eq=constraints @ field.ravel(),
                     bounds=[(0, 1)] * 4 + [(0, None)] * 12)
        assert lp.success
        assert result[key] == pytest.approx(lp.fun, abs=1.e-12)
    observed = cell_area * abs(refs - field).sum(axis=(1, 2)).mean()
    assert result["row_inventory_penalty_m2"] > 0 and result["lateral_placement_penalty_m2"] > 0
    assert (result["fixed_total_floor_m2"] + result["row_inventory_penalty_m2"] +
            result["lateral_placement_penalty_m2"]) == pytest.approx(observed)


def test_spatial_trajectory_difference_uses_fine_knots_and_clipped_endpoints():
    from scripts.compare_hysing_spatial_trajectories import compare
    from scripts.verify_hysing_featflow import HISTORY_FIELDS

    def grid(values):
        return dict(methods={"plic": {}}, bracketing_samples=[
            dict(time_s=t, bubble={"plic": dict.fromkeys(HISTORY_FIELDS, v)}) for t,v in values])
    coarse = grid([(0., 1.), (2., 1.)])
    fine = grid([(0., 0.), (1., 1.), (2., 0.)])
    source = dict(start_s=.5, end_s=1.5, grids={"8": coarse, "16": fine})
    err = compare(source)["comparisons"][0]["methods"]["plic"]["rise_velocity_m_s"]
    assert err["rms"] == pytest.approx(math.sqrt(1/12))
    assert err["signed_mean"] == pytest.approx(.25)
    with pytest.raises(ValueError, match="bracket"):
        compare({**source, "end_s": 3.})


def test_satellite_flux_time_refinement_retains_opposing_face_transfers():
    from scripts.compare_hysing_feedback_steps import satellite_flux_difference

    def snapshot(terminal, left, top):
        window = dict(side="left", margin_radii=0.)
        return dict(satellite_windows=[dict(window, bounds_m=[0., .1, .5, .6])],
                    window_flux_budget=[dict(window, initial_gas_m2=.02, terminal_gas_m2=terminal,
                                             inward_m2=dict(left=left, right=0., bottom=0., top=top))])

    coarse, fine = snapshot(.02, 0., 0.), snapshot(.021, .004, -.003)
    diff, = satellite_flux_difference(coarse, fine)
    assert diff["terminal_gas_difference_m2"] == pytest.approx(.001)
    assert diff["inward_difference_m2"]["top"] == -.003
    assert abs(diff["balance_residual_m2"]) < 1e-15
    with pytest.raises(ValueError, match="unclosed"):
        satellite_flux_difference(coarse, snapshot(.022, .004, -.003))
    fine["satellite_windows"][0]["bounds_m"][1] = .2
    with pytest.raises(ValueError, match="same cells"):
        satellite_flux_difference(coarse, fine)


@pytest.mark.parametrize("width,target", [(3, 0.), (3, .19), (4, .27), (4, .4)])
def test_reflection_area_floor_matches_explicit_constrained_linear_program(width, target):
    import numpy as np
    import torch
    from scipy.optimize import linprog
    from scripts.verify_hysing_reference_spread import reflection_area_floor

    values = np.random.default_rng(121).uniform(size=(3, width))
    cell = .1
    eye = np.tile(np.eye(width), (3, 1))
    cost = np.r_[np.zeros(width), np.full(3*width, cell/3)]
    inequalities = np.block([[eye, -np.eye(3*width)], [-eye, -np.eye(3*width)]])
    equations = [np.r_[np.full(width, cell), np.zeros(3*width)]]
    for j in range(width//2):
        row = np.zeros(4*width)
        row[j], row[width-1-j] = 1., -1.
        equations.append(row)
    lp = linprog(cost, A_ub=inequalities, b_ub=np.r_[values.ravel(), -values.ravel()],
                 A_eq=equations, b_eq=[target]+[0.]*(width//2),
                 bounds=[(0, 1)]*width + [(0, None)]*(3*width))
    assert lp.success
    fields = {i: torch.from_numpy(v[None]) for i, v in enumerate(values)}
    result = reflection_area_floor(fields, cell, target)
    assert result["mean_l1_floor_m2"] == pytest.approx(lp.fun, abs=1.e-12)


def test_terminal_reflection_budget_preserves_rows_and_reports_signed_error_change():
    import torch
    from scripts.verify_hysing_moment_feedback import terminal_reflection_budget

    gas = torch.tensor([[0., .5, 1.], [1., .25, .5]], dtype=torch.float64)
    projected = torch.tensor([[.5, .5, .5], [.75, .25, .75]], dtype=torch.float64)
    result = terminal_reflection_budget(gas, {"original": gas, "mirror_mean": projected}, .25)
    assert result["projection_l1_m2"] == .375
    assert result["gas_area_change_m2"] == 0
    assert result["references"]["original"] == dict(raw_m2=0, symmetric_m2=.375, change_m2=.375)
    assert result["references"]["mirror_mean"] == dict(raw_m2=.375, symmetric_m2=0, change_m2=-.375)


def test_hysing_dimensionless_bubble_observables_recover_si():
    from scripts.verify_hysing_units import compare

    run = compare(2, 8, .01, "plic", exact_disc=True)
    assert run["passed"]
    observations = run["final_observables"]
    for name, scale in {"volume": .25, "xc": .5, "yc": .5, "rise_velocity": .7, "circularity": 1}.items():
        metric = observations[name]
        assert metric["scale_to_si"] == pytest.approx(scale)
        assert metric["bubble_units"] * scale == pytest.approx(metric["si"], abs=1e-10)
    assert observations["volume"]["si"] == pytest.approx(math.pi / 16, abs=1e-12)
    assert observations["xc"]["si"] == pytest.approx(.5, abs=1e-9)
    assert observations["rise_velocity"]["si"] > 0


def test_polygon_moments_in_a_subdivided_row_far_from_origin():
    import numpy as np
    from scripts.verify_hysing_reference_grid import polygon_cell_moments

    h, row = 1/128, 145
    cuts = np.sort(np.random.default_rng(133).uniform(size=73))
    heights = (row + np.r_[0., cuts, 1.]) * h
    # A rectangle covering the rightmost 3/4 of column 32, then 63 full cells.
    left = 32.25*h
    polygon = [(left, heights[0]), *((.75, y) for y in heights), (left, heights[-1])]
    gas, moment = polygon_cell_moments([polygon], 128, 256, h, h)
    assert gas[row, 32] == pytest.approx(.75)
    assert moment[row, 32, 0] == pytest.approx(.75*.125)
    assert moment[row, 32:96, 1].abs().max() < 5e-16
    assert moment[row, 33:96, 0].abs().max() < 5e-16


@pytest.mark.parametrize("nx,ny", [(9,12),(17,20),(33,36)])
def test_rise_speed_on_affine_field_over_off_centre_disk(nx, ny):
    from scripts.verify_hysing_affine_rise import disk_control

    case = disk_control(nx, ny)
    assert case["speeds_m_s"]["affine"] == pytest.approx(case["exact_m_s"], abs=1e-12, rel=0.)
    assert abs(case["speeds_m_s"]["normal_linear"] - case["exact_m_s"]) > 1e-6


def test_unit_audit_retains_first_signed_face_offset_and_removes_constant_gauge():
    import torch
    from types import SimpleNamespace
    from scripts.verify_hysing_units import record_crossings

    solver = SimpleNamespace(dx=.25, dy=.5, time=.1)
    velocity = torch.zeros((3, 2), dtype=torch.float64)
    velocity[2, 1] = -1e-7
    pressure = torch.full((2, 2), .01, dtype=torch.float64)
    fields = [("v_m_s", velocity, 1e-7, .5, 0.),
              ("mean_free_p_Pa", pressure-pressure.mean(), 1e-3, .5, .5)]
    crossings = {}
    record_crossings(crossings, fields, solver, 1)
    solver.time = .2
    record_crossings(crossings, fields, solver, 2)
    assert crossings == {"v_m_s": dict(step=1, time_s=.1, row=2, column=1,
                                       x_m=.375, y_m=1., signed_si_minus_restored=-1e-7,
                                       threshold=1e-7)}


@pytest.mark.parametrize("bubble_units", [False, True])
def test_hysing_half_domain_rest_geometry_and_public_trajectory(bubble_units):
    import torch
    from tensorfvm.twophase_gap import compare_hysing_trajectory, make_hysing_solver, reflect_hysing_half_fields

    full = make_hysing_solver(1, 8, "plic", bubble_units=bubble_units, exact_disc=True)
    half = make_hysing_solver(1, 8, "plic", bubble_units=bubble_units, exact_disc=True,
                              symmetry_half_domain=True)
    assert half.tp.csf_right_angle_sidewalls and not full.tp.csf_right_angle_sidewalls
    assert half.nx*2 == full.nx and half.ny == full.ny and half.dx == full.dx
    alpha, u, v = reflect_hysing_half_fields(half.alpha, half.u, half.v)
    torch.testing.assert_close(alpha, full.alpha, atol=1e-13, rtol=0.)
    assert torch.equal(u, full.u) and torch.equal(v, full.v)
    if not bubble_units:
        data = {"mirror": {"centroid_x_m": [(0., .5), (.001, .5)]}}
        rows = compare_hysing_trajectory(half, data, end=.001)
        for row in rows:
            assert max(map(abs, row["signed_errors"].values())) < 1e-12


def test_reflected_mac_faces_have_one_centreline_face_and_correct_parity():
    import torch
    from tensorfvm.twophase_gap import reflect_hysing_half_fields

    u = torch.tensor([[1., 2., 0.], [3., 4., 0.]])
    v = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    alpha = torch.tensor([[0., .1], [.2, 1.]])
    a, un, vt = reflect_hysing_half_fields(alpha, u, v)
    assert un.shape == (2, 5) and torch.equal(un[:, 3:], -u[:, :2].flip((1,)))
    assert torch.equal(a[:, 2:], alpha.flip((1,)))
    assert torch.equal(vt[:, 2:], v.flip((1,)))
    with pytest.raises(ValueError, match="symmetry plane"):
        reflect_hysing_half_fields(alpha, u+1, v)


def test_centroid_velocity_window_in_physical_time():
    history = [dict(time=t, yc=y) for t, y in [(0., 0.), (1., 1.), (2., 3.), (4., 9.)]]
    # Start at 1.5, halfway between observations with heights 1 and 3.
    assert compute_terminal_velocity(history, window_duration=2.5) == pytest.approx(2.8)
    refined = history[:2]+[dict(time=1.25, yc=1.5)]+history[2:]
    assert compute_terminal_velocity(refined, window_duration=2.5) == pytest.approx(2.8)
    for invalid in (0., -1., 5., float("nan")):
        with pytest.raises(ValueError):
            compute_terminal_velocity(history, window_duration=invalid)
    scaled = [dict(time=r["time"]/2.**48, yc=r["yc"]) for r in history]
    assert compute_terminal_velocity(scaled)/2.**48 == compute_terminal_velocity(history)


def test_gas_centroid_height_bounds():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import gas_centroid_height_bounds

    # Rows of height 2 with gas filling 1/4 and 1/2 of their respective cells.
    # Bottom-filled strip centroids are .25, 2.5; top-filled are 1.75, 3.5.
    liquid = torch.tensor([[.75], [.5]])
    assert gas_centroid_height_bounds(liquid, 2.) == pytest.approx(((.25+2*2.5)/3, (1.75+2*3.5)/3))
    assert gas_centroid_height_bounds(torch.zeros_like(liquid), 2.) == (2., 2.)
    for invalid in (torch.ones_like(liquid), -liquid, liquid * float('nan')):
        with pytest.raises(ValueError):
            gas_centroid_height_bounds(invalid, 2.)


def test_row_adjusted_phase_pressure_recovers_mixed_cells_and_removes_row_offsets():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import row_adjusted_phase_pressure

    gas = torch.tensor([[0., .3, 1.], [.1, .7, .2], [1., 1., 1.]], dtype=torch.float64)
    offsets = torch.tensor([[80.], [-220.], [19.]], dtype=torch.float64)
    assert row_adjusted_phase_pressure(1.-gas, offsets+7.84*gas) == pytest.approx(7.84)
    assert row_adjusted_phase_pressure(1.-gas, offsets.expand_as(gas)) == 0.
    with pytest.raises(ValueError, match="within-row"):
        row_adjusted_phase_pressure(torch.full_like(gas, .333), 7.84*gas)
