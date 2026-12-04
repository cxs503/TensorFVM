"""Tests for the PLIC geometric VOF transport and its minimal verification surface.

The suite is deliberately cheap (tens of milliseconds per case): large-grid
studies live in :mod:`tensorfvm.verification.vof_plic_interface`.  About half of
the cases are **negative evidence** — they assert that the input guards reject
invalid data instead of silently repairing it.
"""

from fractions import Fraction

import pytest
import math
import torch

from tensorfvm.two_phase_vof import VOFTransport
from tensorfvm.verification.vof_plic_interface import (
    donor_advect_periodic,
    exact_step_field,
    negative_evidence,
    zalesak_case,
)
from tensorfvm.verification.vof_rotation import rotation_velocity, zalesak_disk
from tensorfvm.vof_plic import (
    advect_1d_step,
    advect_plic,
    cut_area,
    interface_width_cells,
    plane_constant,
    validate_alpha,
    validate_directional_speed,
    validate_velocity,
    youngs_normal,
)

@pytest.fixture(scope="module", autouse=True)
def disable_gradients_for_plic_tests():
    with torch.no_grad():
        yield


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def _numeric_cut_area(n1: float, n2: float, c: float, samples: int = 400) -> float:
    """Reference area by midpoint quadrature over the unit square."""
    h = 1.0 / samples
    x = (torch.arange(samples, dtype=torch.float64) + 0.5) * h
    xx, yy = torch.meshgrid(x, x, indexing="xy")
    inside = (n1 * xx + n2 * yy) <= c
    return float(inside.to(torch.float64).mean().item())


@pytest.mark.parametrize(
    "n1,n2,c",
    [(1.0, 1.0, 0.5), (1.0, 1.0, 1.5), (2.0, 0.0, 1.0), (-1.0, 2.0, 0.6), (0.6, -1.4, 0.3)],
)
def test_cut_area_matches_quadrature(n1, n2, c):
    """The closed-form cut area agrees with direct quadrature to quadrature error."""
    exact = float(cut_area(torch.tensor(n1), torch.tensor(n2), torch.tensor(c)).item())
    ref = _numeric_cut_area(n1, n2, c)
    assert abs(exact - ref) < 5e-3, (exact, ref)


@pytest.mark.parametrize("n1,n2", [(1., 2.**-35), (-1., 2.**-35), (2.**-35, -1.)])
@pytest.mark.parametrize("fraction", [2.**-37, 0.31, 0.72, 1. - 2.**-36])
def test_near_axis_cut_and_inverse_against_exact_area(n1, n2, fraction):
    # Inclusion-exclusion of four unbounded right triangles, in exact arithmetic.
    normal = torch.tensor([[[n1, n2]]], dtype=torch.float64)
    alpha = torch.tensor([[fraction]], dtype=torch.float64)
    c = plane_constant(alpha, normal).item()
    p, q = abs(Fraction(n1)), abs(Fraction(n2))
    d = Fraction(c) - min(Fraction(n1), 0) - min(Fraction(n2), 0)

    def square(x):
        return max(x, 0) ** 2

    reference = float((square(d) - square(d - p) - square(d - q)
                       + square(d - p - q)) / (2 * p * q))
    assert abs(reference - fraction) < 5e-16
    assert abs(cut_area(n1, n2, c).item() - reference) < 5e-16


def test_reconstruction_is_volume_consistent():
    """Inverting the plane constant reproduces the cell volume fraction."""
    torch.manual_seed(7)
    alpha = torch.rand(12, 9, dtype=torch.float64)
    n = torch.randn(12, 9, 2, dtype=torch.float64)
    n = n / n.norm(dim=-1, keepdim=True)
    c = plane_constant(alpha, n)
    d = c - torch.where(n[..., 0] < 0, n[..., 0], torch.zeros_like(c))
    d = d - torch.where(n[..., 1] < 0, n[..., 1], torch.zeros_like(c))
    area = cut_area(n[..., 0].abs(), n[..., 1].abs(), d)
    assert torch.allclose(area, alpha, atol=1e-12)


def test_youngs_normal_points_from_liquid_to_gas():
    """A horizontal interface (liquid below) must give n = (0, +1)."""
    alpha = torch.zeros(8, 8, dtype=torch.float64)
    alpha[:4, :] = 1.0
    n = youngs_normal(alpha)
    nx_comp, ny_comp = n[3, 3].tolist()
    assert abs(nx_comp) < 1e-12 and abs(ny_comp - 1.0) < 1e-12
    # and the mirror image gives (0, -1)
    n2 = youngs_normal(1.0 - alpha)
    assert abs(n2[3, 3, 0].item()) < 1e-12
    assert abs(n2[3, 3, 1].item() + 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 1-D step transport
# ---------------------------------------------------------------------------
def test_one_dimensional_translation_is_exact():
    """At CFL = 1 a geometric 1-D step is a pure shift (no diffusion at all)."""
    n = 32
    a = torch.zeros(n, dtype=torch.float64)
    a[: n // 2] = 1.0
    dx = 1.0 / n
    moved = a.clone()
    for _ in range(5):
        moved = advect_1d_step(moved, 1.0, dx, dx)  # CFL = 1 → pure shift
    assert torch.allclose(moved, torch.roll(a, 5), atol=1e-15)
    back = a.clone()
    for _ in range(3):
        back = advect_1d_step(back, 1.0, dx, dx, direction=-1)
    assert torch.allclose(back, torch.roll(a, -3), atol=1e-15)


def test_plic_step_interface_stays_sharp():
    """PLIC keeps a sub-cell transition where the donor-cell scheme diffuses."""
    n, cfl, shift = 64, 0.4, 0.3
    dx = 1.0 / n
    nsteps = int(round(shift / (cfl * dx)))
    dt = shift / nsteps
    u = torch.ones((1, n + 1), dtype=torch.float64)
    v = torch.zeros((2, n), dtype=torch.float64)
    a0 = torch.zeros(1, n, dtype=torch.float64)
    a0[0, : n // 2] = 1.0
    exact = exact_step_field(n, nsteps * dt, dx)

    a = a0.clone()
    for k in range(nsteps):
        a = advect_plic(a, u, v, dt, dx, dx, order="xy" if k % 2 == 0 else "yx", clip=False)
    d = a0.clone()
    for k in range(nsteps):
        d = donor_advect_periodic(d, u, v, dt, dx, dx, order="xy" if k % 2 == 0 else "yx")

    # L1 is the sub-cell offset the step has travelled (0.4 Δx), not diffusion
    assert float((a - exact).abs().mean()) < 0.01
    assert interface_width_cells(a) <= 2
    assert interface_width_cells(d) >= 5
    assert float((d - exact).abs().mean()) > 10 * float((a - exact).abs().mean())


def test_one_dimensional_restriction_matches_two_dimensional_path():
    """The dedicated 1-D step is the 1-D restriction of the 2-D geometric sweep.

    Equivalence holds for a monotone interface, where the Youngs normal of the
    donor cell points downstream — the configuration the 1-D formula encodes.  An
    isolated partial cell between a full and an empty neighbour has an ambiguous
    reconstruction (the normal can point either way) and is covered separately by
    the conservation/boundedness tests.
    """
    n = 24
    dx = 1.0 / n
    dt = 0.4 * dx
    a = torch.zeros(1, n, dtype=torch.float64)
    a[0, : n // 3] = 1.0
    u = torch.ones((1, n + 1), dtype=torch.float64)
    v = torch.zeros((2, n), dtype=torch.float64)
    two_d = advect_plic(a, u, v, dt, dx, dx, order="xy", clip=False)
    one_d = advect_1d_step(a, 1.0, dt, dx).reshape(1, n)
    assert torch.allclose(two_d, one_d, atol=1e-13)


# ---------------------------------------------------------------------------
# two-dimensional advection: conservation, boundedness, shape
# ---------------------------------------------------------------------------
def test_mass_conservation_per_step_below_tolerance():
    """Worst per-step relative volume change must stay below 1e-6."""
    n = 32
    alpha0 = zalesak_disk(n)
    u, v, dx = rotation_velocity(n)
    dt = 0.4 * dx / float(u.abs().max())
    a = alpha0.clone()
    worst = 0.0
    for k in range(20):
        vol0 = float(a.sum().item())
        a = advect_plic(a, u, v, dt, dx, dx, order="xy" if k % 2 == 0 else "yx", clip=False)
        worst = max(worst, abs(float(a.sum().item()) - vol0) / vol0)
    assert worst < 1e-6
    assert abs(float(a.sum().item()) - float(alpha0.sum().item())) / float(
        alpha0.sum().item()
    ) < 1e-12


def test_geometric_transport_is_bounded():
    """No compressive limiter is needed: the raw field stays inside [0, 1]."""
    n = 32
    alpha0 = zalesak_disk(n)
    u, v, dx = rotation_velocity(n)
    dt = 0.4 * dx / float(u.abs().max())
    a = alpha0.clone()
    for k in range(20):
        a = advect_plic(a, u, v, dt, dx, dx, order="xy" if k % 2 == 0 else "yx", clip=False)
    assert float(a.min().item()) > -1e-12
    assert float(a.max().item()) < 1.0 + 1e-12


def test_zalesak_shape_and_area_error():
    """One full revolution: area error < 5 %, shape preserved, peak retained."""
    res = zalesak_case(32, cfl=0.8, revolutions=1)
    plic = res["plic"]
    donor = res["donor_cell"]
    assert plic["area_error"] < 0.05
    assert plic["peak_retention"] > 0.95
    assert plic["peak_retention"] > 3.0 * donor["peak_retention"]
    assert plic["l1"] < 0.5 * donor["l1"]
    assert plic["distorted_fraction"] < 0.5 * donor["distorted_fraction"]
    # volume conservation alone is NOT the test: the donor-cell scheme conserves
    # volume exactly while destroying the shape.
    assert donor["area_error"] < 0.05


def test_zalesak_refuses_partial_revolution():
    """A non-integer revolution has no exact discrete reference — refuse it."""
    with pytest.raises(ValueError, match="positive integer"):
        zalesak_case(16, revolutions=0.5)


def test_shipped_donor_cell_costs_shape():
    """Provenance: the algebraic scheme's peak retention is the known deficiency."""
    n = 32
    alpha0 = zalesak_disk(n)
    u, v, dx = rotation_velocity(n)
    dt = 0.4 * dx / float(u.abs().max())
    a = alpha0.clone()
    for _ in range(10):
        a = donor_advect_periodic(a, u, v, dt, dx, dx)
    assert float(a.max().item()) < 0.8 * float(alpha0.max().item())


# ---------------------------------------------------------------------------
# negative evidence: invalid input must be rejected
# ---------------------------------------------------------------------------
def test_rejects_alpha_above_one():
    bad = torch.zeros(4, 4, dtype=torch.float64)
    bad[0, 0] = 1.2
    with pytest.raises(ValueError, match="above 1"):
        validate_alpha(bad)


def test_rejects_alpha_below_zero():
    bad = torch.zeros(4, 4, dtype=torch.float64)
    bad[1, 2] = -0.1
    with pytest.raises(ValueError, match="below 0"):
        validate_alpha(bad)


def test_rejects_non_finite_alpha():
    bad = torch.zeros(2, 2, dtype=torch.float64)
    bad[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        validate_alpha(bad)


def test_rejects_negative_directional_speed():
    with pytest.raises(ValueError, match=">= 0"):
        validate_directional_speed(-0.5)
    assert validate_directional_speed(0.0) == 0.0
    assert validate_directional_speed(0.4) == pytest.approx(0.4)


def test_rejects_non_positive_dt_and_oversized_cfl():
    u = torch.zeros((2, 5), dtype=torch.float64)
    v = torch.zeros((3, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="dt must be > 0"):
        validate_velocity(u, v, 0.0, 0.1, 0.1)
    with pytest.raises(ValueError, match="dt must be > 0"):
        validate_velocity(u, v, -1e-3, 0.1, 0.1)
    with pytest.raises(ValueError, match="CFL"):
        validate_velocity(u + 10.0, v, 0.1, 0.1, 0.1)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_velocity(u, v[:, :3], 0.01, 0.1, 0.1)


def test_negative_face_velocity_is_physical_and_mirrors():
    """Signed velocities are *not* rejected: leftward advection mirrors rightward."""
    n = 16
    dx = 1.0 / n
    dt = 0.4 * dx
    a = torch.zeros(1, n, dtype=torch.float64)
    a[0, 3:6] = 1.0
    right = advect_plic(
        a,
        torch.ones((1, n + 1), dtype=torch.float64),
        torch.zeros((2, n), dtype=torch.float64),
        dt,
        dx,
        dx,
        clip=False,
    )
    left = advect_plic(
        a,
        -torch.ones((1, n + 1), dtype=torch.float64),
        torch.zeros((2, n), dtype=torch.float64),
        dt,
        dx,
        dx,
        clip=False,
    )
    # the mirrored problem: mirror both the field and the velocity
    mirror = advect_plic(
        a.flip(1),
        -torch.ones((1, n + 1), dtype=torch.float64),
        torch.zeros((2, n), dtype=torch.float64),
        dt,
        dx,
        dx,
        clip=False,
    )
    assert torch.allclose(mirror, right.flip(1), atol=1e-13)
    assert abs(float(left.sum().item()) - float(a.sum().item())) < 1e-14


def test_negative_evidence_report_is_complete():
    """Every guard named in the verification report must actually reject."""
    report = negative_evidence()
    for name, entry in report.items():
        if name == "negative_velocity_accepted":
            assert entry["rejected"] is False
            assert abs(entry["mass_drift"]) < 1e-12
        else:
            assert entry["rejected"] is True, name


# ---------------------------------------------------------------------------
# consistency with the shipped transport
# ---------------------------------------------------------------------------
def test_donor_reference_matches_shipped_upwind_stencil():
    """The periodic donor reference reproduces the library stencil on a periodic field."""
    n = 16
    dx = 1.0 / n
    dt = 0.2 * dx
    torch.manual_seed(3)
    a = torch.rand(1, n, dtype=torch.float64) * 0.2  # smooth, so the clip is inactive
    u = torch.full((1, n + 1), 1.0, dtype=torch.float64)
    v = torch.zeros((2, n), dtype=torch.float64)
    ref = donor_advect_periodic(a, u, v, dt, dx, dx)
    lib = VOFTransport(1, n, dx, dx, scheme="upwind").advect(a, u, v, dt)
    # interior cells agree; the boundary cells differ by construction
    # (periodic halo vs zero-gradient ghost), which is exactly the measured
    # transmissive-BC drift reported in the artefacts.
    assert torch.allclose(ref[0, 1:-1], lib[0, 1:-1], atol=1e-13)


def test_interface_width_metric_sanity():
    """The sharpness metric is 0 for a pure step and the band count for a ramp."""
    step = torch.zeros(1, 16, dtype=torch.float64)
    step[0, :8] = 1.0
    assert interface_width_cells(step) == 0.0
    ramp = torch.linspace(0.0, 1.0, 16, dtype=torch.float64).reshape(1, 16)
    assert interface_width_cells(ramp) == pytest.approx(12.0)
    # a periodic step has two transitions; only the widest band is reported
    one_step = torch.zeros(1, 16, dtype=torch.float64)
    one_step[0, :8] = 1.0
    assert interface_width_cells(one_step) == 0.0
    # the band test is strict, so cells sitting exactly on 0 or 1 never count
    assert interface_width_cells(step, lo=0.0, hi=1.0) == 0.0

@pytest.mark.parametrize("ny_normal", [-1., 1.])
def test_horizontal_plane_reconstruction(ny_normal):
    fraction = torch.tensor([[.1, .4, .7, .9]], dtype=torch.float64)
    normal = torch.zeros((*fraction.shape, 2), dtype=fraction.dtype)
    normal[..., 1] = ny_normal
    expected = fraction if ny_normal > 0 else fraction-1
    torch.testing.assert_close(plane_constant(fraction, normal), expected, atol=1e-13, rtol=0.)


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_divergent_split_sweeps_preserve_pure_liquid(order):
    # A corner stream function gives zero net divergence but nonzero separate
    # x and y divergence. The interface lies in a stationary part of the box.
    n = 16
    psi = torch.zeros((n+1, n+1), dtype=torch.float64)
    psi[3:7, 3:7] = .25
    u, v = psi.diff(dim=0), -psi.diff(dim=1)
    alpha = torch.ones((n, n), dtype=u.dtype)
    alpha[:, 10:] = .375
    updated = advect_plic(alpha, u, v, .4, 1., 1., order=order,
                          conservative_bounds=True, split_compression=True)
    torch.testing.assert_close(updated, alpha, atol=1e-13, rtol=0.)


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_recorded_gas_flux_matches_planar_swept_strip(order):
    a = torch.tensor([0., 0., 0.25, 1., 1., 1.], dtype=torch.float64)[:, None].repeat(1, 7)
    u = torch.zeros((6, 8), dtype=a.dtype)
    v = torch.full((7, 7), 0.5, dtype=a.dtype)
    ledger = {}
    moved = advect_plic(a, u, v, 1., 1., 1., order=order, flux_ledger=ledger)
    # Gas occupies the lower 3/4 of row 2. Its upper half-cell contains
    # exactly 1/4 gas, swept through face 3 in the positive y direction.
    torch.testing.assert_close(ledger["gas_flux_y"][3], torch.full_like(v[3], 0.25))
    change = -ledger["gas_flux_y"].diff(dim=0) - ledger["gas_flux_x"].diff(dim=1)
    torch.testing.assert_close(a - moved, change, rtol=0., atol=2e-15)


@pytest.mark.parametrize("split_compression", [True, False])
def test_recorded_budget_closes_cellwise_after_bounding(split_compression):
    gen = torch.Generator().manual_seed(72)
    a = torch.rand((8, 12), dtype=torch.float64, generator=gen)
    a[:4, :4] = 1.
    u = torch.rand((8, 13), dtype=a.dtype, generator=gen) - 0.5
    v = torch.rand((9, 12), dtype=a.dtype, generator=gen) - 0.5
    u[:, [0, -1]] = 0.
    v[[0, -1]] = 0.
    ledger = {}
    kwargs = dict(conservative_bounds=True, split_compression=split_compression)
    reference = advect_plic(a, u, v, 0.4, 0.6, 1.2, **kwargs)
    moved = advect_plic(a, u, v, 0.4, 0.6, 1.2, flux_ledger=ledger, **kwargs)
    assert torch.equal(reference, moved)
    change = (-ledger["gas_flux_y"].diff(dim=0) - ledger["gas_flux_x"].diff(dim=1)
              + ledger["gas_compression"] + ledger["gas_bounds_change"])
    torch.testing.assert_close(a - moved, change, rtol=0., atol=5e-16)
    if not split_compression:
        assert ledger["gas_bounds_change"].abs().max().item() > 1e-3


def test_vertex_dual_integrals_of_diagonal_plane():
    from tensorfvm.vof_plic import vertex_liquid_fraction

    # For X,Y uniform on [0,1], the sum has a triangular distribution.
    def area(c):
        return torch.where(c < 1., .5*c.clamp(0., 1.)**2,
                           1.-.5*(2.-c).clamp(0., 1.)**2)
    y, x = torch.meshgrid(torch.arange(11, dtype=torch.float64),
                          torch.arange(15, dtype=torch.float64), indexing="ij")
    alpha = area(11.375-x-y)
    # Each vertex dual cell starts half a cell further along both axes.
    expected = area(10.375-x[:-1, :-1]-y[:-1, :-1])
    for method in ("youngs", "elvira"):
        measured = vertex_liquid_fraction(alpha, method=method)
        torch.testing.assert_close(measured[2:-2, 2:-2], expected[2:-2, 2:-2], rtol=0., atol=2e-14)


def test_cell_midline_lengths_for_shifted_vertical_interface():
    from tensorfvm.vof_plic import centreline_liquid_fractions

    for fraction, vertical in ((.25, 0.), (.5, .5), (.75, 1.)):
        alpha = torch.ones((5, 7), dtype=torch.float64)
        alpha[:, :3] = 0.
        alpha[:, 3] = fraction
        for phase in (alpha, 1.-alpha):
            fx, fy = centreline_liquid_fractions(phase)
            torch.testing.assert_close(fx, phase, rtol=0., atol=2.e-15)
            expected = phase.clone()
            expected[:, 3] = vertical if phase is alpha else 1.-vertical
            torch.testing.assert_close(fy, expected, rtol=0., atol=2.e-15)


def test_planar_viscosity_does_not_extrapolate_roundoff_slivers():
    from tensorfvm.vof_plic import planar_shear_fraction

    for pure in (0., 1.):
        phase = torch.full((6, 8), pure, dtype=torch.float64)
        phase[2, 4] = torch.nextafter(phase[2, 4], phase.new_tensor(1.-pure))
        for method in ("youngs", "elvira"):
            torch.testing.assert_close(planar_shear_fraction(phase, method=method),
                                       torch.full_like(phase[:-1, :-1], pure), atol=2.e-16, rtol=0.)


@pytest.mark.parametrize("reconstruction", ["youngs", "elvira"])
def test_unsplit_periodic_translation_across_both_boundaries(reconstruction):
    from tensorfvm.vof_plic import translate_periodic_plic

    alpha = torch.zeros((6, 9), dtype=torch.float64)
    alpha[-1, 0] = 1.
    moved = translate_periodic_plic(alpha, -9.25, 6.5, reconstruction=reconstruction)
    expected = torch.zeros_like(alpha)
    expected[[-1, 0], 0] = .375
    expected[[-1, 0], -1] = .125
    torch.testing.assert_close(moved, expected, rtol=0., atol=2.e-15)
    torch.testing.assert_close(translate_periodic_plic(alpha, 2., -4.), alpha.roll((-4, 2), (0, 1)))


@pytest.mark.parametrize("reconstruction", ["youngs", "elvira", "elvira_l1"])
def test_unsplit_translation_of_mixed_diagonal_plane(reconstruction):
    from tensorfvm.vof_plic import translate_periodic_plic

    y, x = torch.meshgrid(torch.arange(19, dtype=torch.float64), torch.arange(15, dtype=torch.float64),
                          indexing="ij")
    def unit_square_fraction(offset):
        return torch.where(offset < 1., .5*offset.clamp(0.,1.)**2,
                           1.-.5*(2.-offset).clamp(0.,1.)**2)
    alpha = unit_square_fraction(14.35-x-y)
    moved = translate_periodic_plic(alpha, -.32, .75, reconstruction=reconstruction)
    exact = unit_square_fraction(14.35-.32+.75-x-y)
    torch.testing.assert_close(moved[3:-3, 3:-3], exact[3:-3, 3:-3], rtol=0., atol=2.e-14)
    assert abs(float(moved.sum()-alpha.sum())) < 5.e-13


def test_unsplit_remap_preserves_nearly_pure_fraction():
    from tensorfvm.vof_plic import translate_periodic_plic

    a = torch.full((3, 7), 2.e-13, dtype=torch.float64)
    out = translate_periodic_plic(a, .375, -.8)
    torch.testing.assert_close(out, a, rtol=0., atol=1.e-25)


@pytest.mark.parametrize("cx, cy", [(.3,.8), (-.3,.8), (.3,-.8), (-.3,-.8),
                                     (1.,1.), (-1.,0.), (0.,.75), (0.,0.)])
def test_unsplit_geometric_face_flux_closes_each_periodic_cell(cx, cy):
    from tensorfvm.vof_plic import translate_periodic_plic

    rng = torch.Generator().manual_seed(184)
    alpha = torch.rand(9, 7, dtype=torch.float64, generator=rng)
    alpha[1:4, :2] = 0.
    alpha[3:6, 2:5] = 1.
    ledger = {}
    moved = translate_periodic_plic(alpha, cx, cy, flux_ledger=ledger)
    x, y = ledger["gas_flux_x"], ledger["gas_flux_y"]
    torch.testing.assert_close(x[:, 0], x[:, -1])
    torch.testing.assert_close(y[0], y[-1])
    torch.testing.assert_close(moved - alpha, x.diff(dim=1) + y.diff(dim=0), atol=3e-15, rtol=0.)
    for flux, shift in ((x, cx), (y, cy)):
        assert flux.min() >= min(0., shift) - 1.e-14
        assert flux.max() <= max(0., shift) + 1.e-14


def test_diagonal_translation_partitions_a_full_cell_equally_between_exit_faces():
    from tensorfvm.vof_plic import translate_periodic_plic

    alpha = torch.ones((5, 5), dtype=torch.float64)
    alpha[2, 2] = 0.
    ledger = {}
    translate_periodic_plic(alpha, 1., 1., flux_ledger=ledger)
    x, y = ledger["gas_flux_x"], ledger["gas_flux_y"]
    assert x[2, 3] == x[3, 3] == y[3, 2] == y[3, 3] == .5
    assert x.sum() == y.sum() == 1.
    with pytest.raises(ValueError, match="one cell"):
        translate_periodic_plic(alpha, -1.25, 0., flux_ledger={})


def test_translated_disk_matches_analytic_corner_exit_split():
    from scripts.verify_hysing_corner_transport import run

    radius = .0182335
    symmetric = run(32, radius, 0., True)
    assert abs(symmetric["upper_error_per_disk"]) < 1.e-12
    assert abs(symmetric["inward_error_per_disk"]) < 1.e-12
    offset = run(32, radius, radius/2**.5, True)
    # The cap cut at half a radius occupies 1/3 - sqrt(3)/(4*pi) of the disk.
    expected_fraction = 1./3. - 3**.5 / (4.*math.pi)
    area = math.pi * radius**2
    assert offset["exact_upper_m2"]/area == pytest.approx(expected_fraction)
    assert abs(offset["measured_upper_m2"]/area - expected_fraction) < .01


@pytest.mark.parametrize("fraction, normal, moments", [
    (.125, (1., 1.), (-1./24., -1./24.)),
    (.5, (2., 1.), (-11./96., -1./24.)),
    (.5, (-1., 2.), (1./24., -11./96.)),
    (.25, (1., 0.), (-3./32., 0.)),
    (.875, (-1., -1.), (1./24., 1./24.)),
    (0., (3., 2.), (0., 0.)),
    (1., (-3., 2.), (0., 0.)),
])
def test_cut_moments_for_triangles_trapezoids_and_complements(fraction, normal, moments):
    from tensorfvm.vof_plic import cut_centered_moments

    alpha = torch.tensor([[fraction]], dtype=torch.float64)
    n = torch.tensor([[normal]], dtype=torch.float64)
    torch.testing.assert_close(cut_centered_moments(alpha, n)[0, 0],
                               torch.tensor(moments, dtype=torch.float64), atol=2.e-16, rtol=0.)


def test_plic_common_gas_resolves_parallel_opposed_and_perpendicular_cuts():
    from tensorfvm.vof_plic import common_gas_fraction

    left = torch.tensor([[0., .5, 1.]]*3, dtype=torch.float64)
    assert common_gas_fraction(left, left)[1, 1] == pytest.approx(.5)
    assert common_gas_fraction(left, 1.-left)[1, 1] == pytest.approx(0.)
    assert common_gas_fraction(left, left.T)[1, 1] == pytest.approx(.25)
    assert common_gas_fraction(left.T, left)[1, 1] == pytest.approx(.25)


@pytest.mark.parametrize("method", ["youngs", "elvira"])
def test_common_gas_is_symmetric_bounded_and_volume_consistent(method):
    from tensorfvm.vof_plic import common_gas_fraction

    rng = torch.Generator().manual_seed(478)
    a, b = [torch.rand((8,11), dtype=torch.float64, generator=rng) for _ in range(2)]
    a[:2] = 0.
    b[2:4] = 1.
    common = common_gas_fraction(a, b, reconstruction=method)
    torch.testing.assert_close(common, common_gas_fraction(b, a, reconstruction=method), atol=2.e-14, rtol=0.)
    torch.testing.assert_close(common_gas_fraction(a, a, reconstruction=method), 1.-a, atol=2.e-14, rtol=0.)
    assert (common >= (1.-a-b).clamp_min(0.)-2.e-14).all()
    assert (common <= (1.-a).minimum(1.-b)+2.e-14).all()


@pytest.mark.parametrize("axis", ["x", "y"])
def test_half_face_plic_flux_resolves_counterflow_across_a_plane(axis):
    # Vertical transport with gas on the left and liquid on the right of
    # each mixed face. Transposition produces the horizontal transport case.
    alpha = torch.tensor([[0., 0., .5, 1., 1.]]*5, dtype=torch.float64)
    u = alpha.new_zeros((5, 6, 2))
    v = alpha.new_zeros((6, 5, 2))
    v[:, 2, 0], v[:, 2, 1] = 1., -1.
    if axis == "x":
        alpha = alpha.T
        u, v = v.transpose(0, 1), u.transpose(0, 1)
    ledger = {}
    final = advect_plic(alpha, u, v, .25, 1., 1., flux_ledger=ledger, half_face_velocities=True)
    gas = ledger["gas_flux_" + axis]
    crossing = gas[2, :] if axis == "x" else gas[:, 2]
    torch.testing.assert_close(crossing, torch.full_like(crossing, .125), rtol=0., atol=1.e-14)
    torch.testing.assert_close(final, alpha, rtol=0., atol=1.e-14)
    with pytest.raises(ValueError, match="CFL"):
        advect_plic(alpha, u, v, 1.01, 1., 1., half_face_velocities=True)


@pytest.mark.parametrize("reconstruction", ["youngs", "elvira"])
def test_equal_half_face_speeds_recover_the_full_face_flux_in_both_sweeps(reconstruction):
    generator = torch.Generator().manual_seed(375)
    alpha = torch.rand((7, 11), generator=generator, dtype=torch.float64)
    u = .2*torch.randn((7,12), generator=generator, dtype=alpha.dtype)
    v = .1*torch.randn((8,11), generator=generator, dtype=alpha.dtype)
    u[:, [0,-1]], v[[0,-1], :] = 0., 0.
    args = dict(order="yx", conservative_bounds=True, split_compression=True, reconstruction=reconstruction)
    full, half = {}, {}
    a = advect_plic(alpha, u, v, .1, .5, .75, flux_ledger=full, **args)
    b = advect_plic(alpha, u[..., None].expand(-1,-1,2), v[..., None].expand(-1,-1,2),
                    .1, .5, .75, flux_ledger=half, half_face_velocities=True, **args)
    torch.testing.assert_close(a, b, atol=1.e-14, rtol=0.)
    for key in ("gas_flux_x", "gas_flux_y", "gas_compression", "gas_bounds_change"):
        torch.testing.assert_close(full[key], half[key], atol=1.e-14, rtol=0.)


def test_linear_half_faces_preserve_the_mean_and_resolve_tangential_shear():
    from tensorfvm.vof_plic import linear_half_face_velocities

    u = torch.arange(4, dtype=torch.float64)[:, None].expand(-1, 7)
    v = (-2.*torch.arange(6, dtype=torch.float64))[None, :].expand(5, -1)
    U, V = linear_half_face_velocities(u, v)
    torch.testing.assert_close(U[..., 0], u-.25)
    torch.testing.assert_close(V[..., 0], v+.5)
    torch.testing.assert_close(U.mean(dim=-1), u)
    torch.testing.assert_close(V.mean(dim=-1), v)
    peaked = u.clone()
    peaked[2] = 5.
    sides, _ = linear_half_face_velocities(peaked, v)
    torch.testing.assert_close(sides[2, :, 0], sides[2, :, 1])
    single = u[:1]
    halves, _ = linear_half_face_velocities(single, v[:2])
    torch.testing.assert_close(halves[..., 0], single)


@pytest.mark.parametrize("endpoints", [False, True])
def test_coupled_half_face_transport_uses_face_cfl_and_keeps_sealed_flux_zero(endpoints):
    from scripts.verify_hysing_units import make_hysing_solver
    from tensorfvm.vof_plic import linear_half_face_velocities

    s = make_hysing_solver(2, 8, "plic", mass_momentum=True, record_plic_fluxes=True,
                           half_face_velocities=not endpoints, linear_face_flux=endpoints)
    s.u[:, 1:-1] = torch.linspace(-100., 100., s.ny)[:, None]
    u, v = linear_half_face_velocities(s.u, s.v, endpoints=endpoints)
    assert s.stable_time_step() <= .4*s.dx/float(u.abs().max())
    s.step(.1*s.stable_time_step())
    ledger = s.plic_flux_ledger
    assert torch.count_nonzero(ledger["gas_flux_x"][:, [0, -1]]) == 0
    assert torch.count_nonzero(ledger["gas_flux_y"][[0, -1]]) == 0
    assert torch.isfinite(s.alpha).all()


@pytest.mark.parametrize("method", ["youngs", "elvira"])
def test_interface_height_offsets_for_horizontal_and_vertical_cuts(method):
    from tensorfvm.vof_plic import interface_height_offsets

    dy = .3
    alpha = torch.tensor([[1.,1.,1.],[1.,1.,1.],[.25,.25,.25],[0.,0.,0.],[0.,0.,0.]], dtype=torch.float64)
    x, y = interface_height_offsets(alpha, dy, method=method)
    assert torch.allclose(x[2], x.new_full((2,), -.25*dy))
    assert torch.allclose(y[1], y.new_full((3,), .25*dy))
    assert torch.allclose(y[2], y.new_full((3,), -.75*dy))
    xc, yc = interface_height_offsets(1.-alpha, dy, method=method)
    torch.testing.assert_close(x, xc)
    torch.testing.assert_close(y, yc)
    vx, vy = interface_height_offsets(alpha.T, dy, method=method)
    assert float(vx.abs().max()) < 1.e-14
    assert float(vy.abs().max()) < 1.e-14


@pytest.mark.parametrize("pressure_form", ["total", "reduced"])
@pytest.mark.parametrize("potential", [True, "length_weighted"])
def test_interface_potential_balances_an_off_face_hydrostatic_layer(pressure_form, potential):
    from scripts.verify_hysing_units import make_hysing_solver

    s = make_hysing_solver(2, 8, "plic", mass_momentum=True, plic_gravity=potential)
    s.tp.pressure_form = pressure_form
    layer = torch.zeros_like(s.alpha)
    layer[:11] = 1.
    layer[11] = .25
    s.set_alpha(layer)
    s.initialize_hydrostatic_pressure(discrete=True)
    assert s.hydrostatic_balance_residual()["max_residual"] < 1.e-10
    s.step(.0001)
    assert float(s.u.abs().max()) < 1.e-12
    assert float(s.v.abs().max()) < 1.e-12
    torch.testing.assert_close(s.alpha, layer)


@pytest.mark.parametrize("method", ["youngs", "elvira"])
@pytest.mark.parametrize("stretch", [.6, 1.7])
def test_planar_extension_remaps_a_mixed_slab_with_exact_open_boundary_area(method, stretch):
    from tensorfvm.vof_plic import extend_plic

    def coverage(size, low, high):
        edge = torch.arange(size, dtype=torch.float64)
        return (torch.minimum(edge+1., edge.new_tensor(high))
                - torch.maximum(edge, edge.new_tensor(low))).clamp_min(0.)

    nx, ny = 12, 9
    cx, cy = 7.375, 3.625
    low, high = 2.25, 6.4
    gas = coverage(nx, low, high).expand(ny, -1)
    width = coverage(nx, cx+stretch*(low-cx), cx+stretch*(high-cx))
    height = coverage(ny, cy-cy/stretch, cy+(ny-cy)/stretch)
    exact = height[:, None]*width
    liquid = extend_plic(1.-gas, stretch, (cx, cy), reconstruction=method)
    assert torch.allclose(1.-liquid, exact, atol=1.e-13, rtol=0.)
    complementary = extend_plic(gas, stretch, (cx, cy), reconstruction=method, outside_liquid_fraction=0.)
    assert torch.allclose(complementary, exact, atol=1.e-13, rtol=0.)


def test_planar_extension_with_no_intersection_and_identity():
    from tensorfvm.vof_plic import extend_plic
    a = torch.arange(48, dtype=torch.float32).reshape(6,8)/47
    assert torch.equal(extend_plic(a, 1., (2., 3.)), a)
    assert torch.equal(extend_plic(a, 2., (30., 3.), outside_liquid_fraction=.25), torch.full_like(a,.25))
    with pytest.raises(ValueError, match="positive stretch"):
        extend_plic(a, 0., (0., 0.))


def test_manufactured_extensional_flow_and_ellipse_reference():
    from scripts.verify_hysing_fragment_extension import ellipse_fraction, extension_faces
    n, length, centre = 48, .375, (.19, .18)
    h = length/n
    u, v = extension_faces(n, length, centre)
    assert float((u.diff(dim=1)+v.diff(dim=0)).abs().max()) < 1.e-14
    assert float(u[:, [0,-1]].abs().max()) < 1.e-14
    assert float(v[[0,-1]].abs().max()) < 1.e-14
    assert u[n//2,n//2] == pytest.approx(n//2*h-centre[0])
    for stretch in (1., 4.):
        gas = ellipse_fraction(n, length, centre, .018, stretch)
        assert float(gas.sum())*h*h == pytest.approx(math.pi*.018**2, rel=1.e-12)


def test_planar_extension_of_mixed_patch_is_conservative_and_axis_symmetric():
    from tensorfvm.vof_plic import extend_plic
    gas = torch.zeros(12,16,dtype=torch.float64)
    gas[4:8,6:10] = torch.tensor([[0., .05, .25, 0.], [.3, .75, 1., .15],
                                  [.1, .6, .9, .1], [0., .1, .15, 0.]])
    centre = (8.2, 5.9)
    liquid = extend_plic(1.-gas, 1.3, centre)
    transposed = extend_plic(1.-gas.T, 1./1.3, centre[::-1])
    assert torch.allclose(liquid, transposed.T, atol=1.e-13, rtol=0.)
    assert float((1.-liquid).sum()) == pytest.approx(float(gas.sum()), abs=1.e-12)


@pytest.mark.parametrize("slope", [-1., 0., 1.])
def test_facet_strain_in_an_affine_mac_field_on_rectangles(slope):
    from scripts.verify_hysing_interface_strain import facet_strain
    from tensorfvm.vof_plic import cut_area
    dx, dy, n = .02, .01, 15
    edge = torch.arange(n+1,dtype=torch.float64)
    centres = edge[:-1]+.5
    i = j = 7
    # The interface crosses the centre of the observation cell, with tangent
    # (dx, slope*dy). Both the segment length and its strain are known.
    plane = (j+.5-slope*(i+.5)) - (edge[:-1,None]-slope*edge[None,:-1])
    alpha = cut_area(-slope,1.,plane)
    u = .8*edge[None,:]*dx+.3*centres[:,None]*dy
    v = .5*centres[None,:]*dx-.8*edge[:,None]*dy
    lengths, rates = facet_strain(alpha,u,v,dx,dy,"youngs")
    segment = math.hypot(dx,slope*dy)
    exact_rate = (.8*dx**2-.8*(slope*dy)**2+.8*slope*dx*dy)/segment**2
    assert lengths[j,i] == pytest.approx(segment,abs=1.e-13)
    assert rates[j,i] == pytest.approx(exact_rate,abs=1.e-12)


def test_material_quadrature_recovers_exact_plic_area_and_centroid_on_subdivision():
    from scripts.verify_hysing_material_transport import gas_markers
    from tensorfvm.vof_plic import cut_area, cut_centered_moments, reconstruct
    edge = torch.arange(9,dtype=torch.float64)
    alpha = cut_area(.4,1.,4.23-.4*edge[None,:]-edge[:,None])
    normal, _ = reconstruct(alpha,plane_tolerance=0.)
    gas = 1.-alpha
    moments = cut_centered_moments(gas,-normal)
    expected_x = float((gas*(edge[None,:]+.5)+moments[:,:,0]).sum())*.2/float(gas.sum())
    expected_y = float((gas*(edge[:,None]+.5)+moments[:,:,1]).sum())*.3/float(gas.sum())
    for m in (1,3,5):
        points, weights = gas_markers(alpha,.2,.3,m)
        assert weights.sum() == pytest.approx(float(gas.sum())*.2*.3, abs=1.e-13)
        assert (points[:,0]*weights).sum()/weights.sum() == pytest.approx(expected_x, abs=1.e-13)
        assert (points[:,1]*weights).sum()/weights.sum() == pytest.approx(expected_y, abs=1.e-13)


def test_material_marker_step_converges_to_exact_extensional_trajectory():
    import numpy as np
    from scripts.verify_hysing_material_transport import transport
    h = .1
    edges = np.arange(11)*h
    u = np.broadcast_to(edges-.5,(10,11))
    v = np.broadcast_to((.5-edges)[:,None],(11,10))
    start = np.array([[.32,.38],[.53,.62]])
    t = .33
    exact = .5+(start-.5)*np.array([np.exp(t),np.exp(-t)])
    errs = [np.linalg.norm(transport(start,u,v,h,h,t,m)-exact) for m in (2,4,8)]
    assert 3.7 < errs[0]/errs[1] < 4.3
    assert 3.7 < errs[1]/errs[2] < 4.3


def test_material_triangle_cut_integral_is_exact_under_affine_shear():
    import numpy as np
    from scripts.hysing_material_triangles import material_triangles, triangle_inventory

    # The 4 by 2 rectangle maps to (x, y+x/2). The part below y'=1
    # is a triangle with base 2 and height 1. This cut intersects the
    # interior of multiple elements at every subdivision.
    liquid = torch.ones(5,6,dtype=torch.float64)
    liquid[:2,:4] = 0.
    for m in (1,3):
        points, indices, weights = material_triangles(liquid,1.,1.,m)
        moved = points.copy()
        moved[:,1] += .5*moved[:,0]
        observed = triangle_inventory(moved,indices,weights,1.)
        assert observed['gas_m2'] == pytest.approx(8.)
        assert observed['skirt_m2'] == pytest.approx(1.)
        assert observed['gas_centroid_y_m'] == pytest.approx(2.)
        assert observed['relative_area_distortion'] < 1.e-14
        assert observed['inverted_weight_share'] == 0.
        flipped = triangle_inventory(moved*np.array([-1.,1.]),indices,weights,1.)
        assert flipped['inverted_weight_share'] == pytest.approx(1.)


def test_material_triangles_preserve_a_mixed_plic_patch_mass_and_first_moments():
    from scripts.hysing_material_triangles import material_triangles, triangle_inventory
    from scripts.verify_hysing_material_transport import gas_markers
    from tensorfvm.vof_plic import cut_area
    edges = torch.arange(9,dtype=torch.float64)
    alpha = cut_area(-.4,1.,3.71+.4*edges[None,:]-edges[:,None])
    particles, weights = gas_markers(alpha,.2,.3,1)
    expected_y = float((particles[:,1]*weights).sum()/weights.sum())
    for m in (1,2,4):
        p, indices, w = material_triangles(alpha,.2,.3,m)
        result = triangle_inventory(p,indices,w,.9)
        assert result['gas_m2'] == pytest.approx(float(weights.sum()),abs=1.e-13)
        assert result['gas_centroid_y_m'] == pytest.approx(expected_y,abs=1.e-13)
        assert result['skirt_m2'] == pytest.approx(float((1.-alpha[:3]).sum())*.06,abs=1.e-13)


def test_continuous_mac_interpolation_reproduces_face_flux_and_cell_divergence():
    import numpy as np
    from scripts.hysing_mac_streamfunction import MACStreamfunction
    nx, ny = 14, 10
    dx, dy = 1./nx, .7/ny
    x = np.arange(nx+1)*dx
    y = np.arange(ny+1)*dy
    psi = np.sin(2.*np.pi*x)[None,:]*np.sin(np.pi*y/.7)[:,None]**2
    u = np.diff(psi,axis=0)/dy
    v = -np.diff(psi,axis=1)/dx
    velocity = MACStreamfunction(u,v,dx,dy)
    assert velocity.max_face_mismatch < 1.e-12
    a, b = .5-.5/np.sqrt(3.), .5+.5/np.sqrt(3.)
    for component, target, ex, ey in ((0,u,0.,dy),(1,v,dx,0.)):
        yy, xx = np.indices(target.shape)
        p = np.column_stack((xx.ravel()*dx,yy.ravel()*dy))
        # Two-point Gauss integration is exact for the normal velocity
        # polynomial along each face, including the edges of the tank.
        average = .5*(velocity(p+a*np.array([ex,ey]))+velocity(p+b*np.array([ex,ey])))
        assert np.max(np.abs(average[:,component].reshape(target.shape)-target)) < 1.e-12
    p = np.array([[.37,.243],[.28,.169]])
    h = 1.e-6
    div = ((velocity(p+[h,0])-velocity(p-[h,0]))[:,0]+
           (velocity(p+[0,h])-velocity(p-[0,h]))[:,1])/(2.*h)
    assert np.max(np.abs(div)) < 1.e-7
    for p in (np.array([[5*dx,.223]]),np.array([[.31,4*dy]])):
        assert np.max(np.abs(velocity(p+1.e-11)-velocity(p-1.e-11))) < 1.e-8
    assert np.max(np.abs(velocity(np.array([[.33,0.],[.42,.7]])))) < 1.e-12


def test_material_markers_resolve_concave_outlines_and_polygon_union():
    import numpy as np
    from scripts.verify_hysing_material_transport import polygon_membership
    l_shape = [(0.,0.),(2.,0.),(2.,1.),(1.,1.),(1.,2.),(0.,2.)]
    triangle = [(1.,1.),(3.,1.),(2.,3.)]
    probes = np.array([[.5,1.5],[1.2,1.8],[2.,1.8],[1.5,.5],[3.1,1.1]])
    assert polygon_membership(probes,[l_shape]).tolist() == [True,False,False,True,False]
    assert polygon_membership(probes,[l_shape,triangle,triangle[::-1]]).tolist() == [True,False,True,True,False]
    assert polygon_membership(np.empty((0,2)),[triangle]).size == 0


def test_masked_split_compression_conserves_mass_with_atmospheric_face_closure():
    from tensorfvm.vof_plic import advect_plic

    # This MAC curl has only its atmospheric boundary flux replaced. The
    # resulting top row has equal and opposite nonzero cell divergences.
    psi = torch.zeros((7,9),dtype=torch.float64)
    psi[1:,1:-1] = (torch.arange(1,7,dtype=psi.dtype)[:,None]/6.
                     * torch.tensor([.1,.2,.3,.4,.3,.2,.1]))
    u, v = psi.diff(dim=0), -psi.diff(dim=1)
    v[-1] = 0.
    a = torch.full((6,8),.25,dtype=psi.dtype)
    a[:,:4] = .75
    mask = torch.ones_like(a,dtype=torch.bool)
    mask[-1] = False
    for order in ("xy","yx"):
        ledger = {}
        moved = advect_plic(a,u,v,.25,1.,1.,order=order,conservative_bounds=True,
                            split_compression=mask,flux_ledger=ledger)
        assert float(moved.sum()) == pytest.approx(float(a.sum()),abs=1.e-12)
        assert torch.allclose(ledger["gas_compression"][-1], .25*(u[-1].diff()+v[-1]-v[-2]),atol=1.e-14)
        with pytest.raises(ValueError,match="mask"):
            advect_plic(a,u,v,.25,1.,1.,conservative_bounds=True,split_compression=mask[:-1])


@pytest.mark.parametrize("transpose", [False, True])
def test_linear_face_flux_integrates_counterflow_across_a_partly_wet_face(transpose):
    # The central row holds liquid up to y=0.3. With Courant number
    # C(y)=-0.1+0.8y, the donor changes at y=0.125, inside the liquid.
    alpha = torch.tensor([1., 1., .3, 0., 0.], dtype=torch.float64)[:, None].expand(5, 8)
    u = alpha.new_zeros((5, 9, 2))
    u[2, :, 0], u[2, :, 1] = -.1, .7
    v = alpha.new_zeros((6, 8, 2))
    if transpose:
        alpha, u, v = alpha.T, v.transpose(0, 1), u.transpose(0, 1)
    ledger = {}
    result = advect_plic(alpha, u, v, 1., 1., 1., linear_face_flux=True, flux_ledger=ledger)
    axis = "y" if transpose else "x"
    for name, expected in (("liquid_positive_", .5*.175*.14),
                           ("gas_positive_", .5*.875*.7 - .5*.175*.14),
                           ("gas_flux_", .3 - (-.1*.3 + .4*.3**2))):
        values = ledger[name + axis]
        row = values[:, 2] if transpose else values[2]
        torch.testing.assert_close(row, torch.full_like(row, expected), atol=2.e-14, rtol=0.)
    torch.testing.assert_close(result, alpha, atol=2.e-14, rtol=0.)


def test_constant_endpoint_speeds_recover_signed_full_face_transport():
    generator = torch.Generator().manual_seed(743)
    alpha = torch.rand(7, 11, generator=generator, dtype=torch.float64)
    u = .4*torch.randn(7, 12, generator=generator, dtype=alpha.dtype)
    v = .3*torch.randn(8, 11, generator=generator, dtype=alpha.dtype)
    u[:, [0, -1]], v[[0, -1], :] = 0., 0.
    options = dict(conservative_bounds=True, split_compression=True, order="yx")
    full, linear = {}, {}
    a = advect_plic(alpha, u, v, .2, 1., 1., flux_ledger=full, **options)
    b = advect_plic(alpha, u[..., None].expand(-1, -1, 2), v[..., None].expand(-1, -1, 2),
                    .2, 1., 1., linear_face_flux=True, flux_ledger=linear, **options)
    torch.testing.assert_close(a, b, atol=2.e-14, rtol=0.)
    for key in ("gas_flux_x", "gas_flux_y"):
        torch.testing.assert_close(full[key], linear[key], atol=2.e-14, rtol=0.)


@pytest.mark.parametrize("transpose", [False, True])
def test_exact_swept_phase_depth_for_an_oblique_strip(transpose):
    # Face speed ranges from 0 to 1. The west donor contains liquid only
    # within 0.4 cell widths of its east face.
    alpha = torch.tensor([[0.,0.,.4,1.,1.]]*6, dtype=torch.float64)
    u = alpha.new_zeros((6,6,2))
    u[:,3,1] = 1.
    v = alpha.new_zeros((7,5,2))
    axis = "x"
    if transpose:
        alpha,u,v,axis = alpha.T,v.transpose(0,1),u.transpose(0,1),"y"
    ledger = {}
    advect_plic(alpha,u,v,1.,1.,1.,linear_face_flux=True,swept_depth_moments=True,
                flux_ledger=ledger,conservative_bounds=True)
    depth = ledger["positive_depth_"+axis]
    measured = depth[3,2] if transpose else depth[2,3]
    liquid = .4**3/6 + .6*.4**2/2
    torch.testing.assert_close(measured, alpha.new_tensor([liquid, 1/6-liquid]), rtol=0., atol=2.e-15)
    assert not torch.count_nonzero(ledger["negative_depth_"+axis])
    advect_plic(alpha,u.mean(-1),v.mean(-1),1.,1.,1.,flux_ledger=ledger,conservative_bounds=True)
    assert not any("depth" in key or "peak_courant" in key for key in ledger)


@pytest.mark.parametrize("transpose", [False,True])
def test_shared_gas_aperture_intersects_both_incident_traces(transpose):
    from tensorfvm.vof_plic import shared_gas_apertures

    # Gas intervals [1/4,1], [0,1/2], [1/2,1], empty and full.
    alpha = torch.tensor([[.25,.5,.5,1.,0.]], dtype=torch.float64)
    normal = torch.tensor([[[0.,1.],[0.,-1.],[0.,1.],[0.,1.],[0.,1.]]],dtype=alpha.dtype)
    cut = torch.tensor([[.25,-.5,.5,.4,.4]], dtype=alpha.dtype)
    if transpose:
        alpha, normal, cut = alpha.T, normal.transpose(0,1).flip((-1,)), cut.T
    x, y = shared_gas_apertures(alpha,normal,cut)
    face = y.T if transpose else x
    assert face.tolist()[0] == pytest.approx([.25,0.,0.,0.])


def test_shared_gas_aperture_includes_full_neighbour_and_normal_cut():
    from tensorfvm.vof_plic import shared_gas_apertures

    alpha = torch.tensor([[0.,.5,0.]], dtype=torch.float64)
    normal = torch.tensor([[[1.,0.],[1.,0.],[1.,0.]]],dtype=alpha.dtype)
    x, y = shared_gas_apertures(alpha,normal,torch.full_like(alpha,.5))
    assert x.tolist()[0] == pytest.approx([0.,1.])
    assert y.shape == (0,3)


def test_parallel_band_area_moment_identifies_both_faces_of_a_thin_strip():
    from tensorfvm.vof_plic import band_plane_constants, shared_band_apertures

    # Gas between y=.25 and .5 occupies a quarter of each cell.
    f = torch.full((1,3),.25,dtype=torch.float64)
    normal = torch.tensor([0.,2.],dtype=f.dtype).expand(1,3,2)
    moment = f*(.375-.5)
    lower, upper = band_plane_constants(f,normal,moment)
    torch.testing.assert_close(lower,torch.full_like(f,.5),atol=2e-15,rtol=0.)
    torch.testing.assert_close(upper,torch.ones_like(f),atol=2e-15,rtol=0.)
    x,y = shared_band_apertures(f,normal,lower,upper)
    torch.testing.assert_close(x,f[:,:-1],atol=2e-15,rtol=0.)
    assert y.shape == (0,3)
    with pytest.raises(ValueError,match="attainable"):
        band_plane_constants(f,normal,torch.ones_like(f))


def test_parallel_band_handles_empty_full_and_a_boundary_strip():
    from tensorfvm.vof_plic import band_plane_constants, shared_band_apertures

    f = torch.tensor([[0.,1.,.25]],dtype=torch.float64)
    normal = torch.tensor([1.,0.],dtype=f.dtype).expand(1,3,2)
    moment = torch.tensor([[0.,0.,-.09375]],dtype=f.dtype)
    low,high = band_plane_constants(f,normal,moment)
    assert low.tolist()[0] == pytest.approx([0.,0.,0.])
    assert high.tolist()[0] == pytest.approx([0.,1.,.25])
    x,_ = shared_band_apertures(f,normal,low,high)
    assert x.tolist()[0] == pytest.approx([0.,1.])


def test_oblique_band_matches_independent_clipped_polygon_moments():
    from scripts.verify_plic_parallel_band import measure
    result = measure()
    assert result["cases"] >= 190
    assert result["max_area_error"] < 1.e-14
    assert result["max_projected_moment_error"] < 1.e-14
    assert result["max_symmetric_difference"] < 1.e-13


def test_periodic_band_translation_transports_both_centred_moments():
    from scripts.verify_plic_band_transport import measure
    for step in ((-.25,.375),(2.,-1.)):
        result = measure((2,-1),.25,step,3,cells=16,infer_normal=True)
        assert result["max_fraction_error"] < 2.e-13
        assert result["max_moment_component_error"] < 2.e-13
        assert result["max_total_area_drift_cells"] < 2.e-12
        assert result["max_direction_sine_error"] < 1.e-12
        assert result["estimated_cell_steps"] > 0


def test_band_direction_excludes_missing_sections_and_inconsistent_central_moment():
    from tensorfvm.vof_plic import estimate_band_normal
    f = torch.zeros((13,13),dtype=torch.float64)
    f[6] = .25
    moments = torch.zeros((*f.shape,2),dtype=f.dtype)
    normals,valid = estimate_band_normal(f,moments)
    assert valid[6,6] and not valid[6,0]
    assert abs(float(normals[6,6,1])) == pytest.approx(1.)
    moments[6,6,1] = .03
    _,valid = estimate_band_normal(f,moments)
    assert not valid[6,6]
    f.fill_(.25)
    assert not estimate_band_normal(f,moments,periodic=True)[1].any()


def test_moment_aligned_single_cut_recovers_normals_from_polygon_centroids():
    import numpy as np
    from scripts.verify_plic_parallel_band import clip, polygon_area_moment
    from tensorfvm.vof_plic import moment_aligned_normal

    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    rows = []
    for angle in (0.,17.,45.,71.,121.,195.,270.,315.):
        direction = np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        for shift in (-.35,0.,.35):
            area,moment = polygon_area_moment(clip(square,direction,.5*direction.sum()+shift))
            rows.append((area,moment,direction))
    fractions, moments, expected = [torch.from_numpy(np.stack(v)) for v in zip(*rows)]
    normals = moment_aligned_normal(fractions,moments,torch.ones_like(expected))
    torch.testing.assert_close(normals,expected,atol=5.e-13,rtol=0.)
    empty = moment_aligned_normal(torch.zeros_like(fractions),torch.zeros_like(moments),expected)
    torch.testing.assert_close(empty,expected)


def test_local_band_tangent_uses_neighbour_sections_of_a_taper():
    from tensorfvm.vof_plic import estimate_band_normal

    f = torch.zeros((9,9),dtype=torch.float64)
    f[4] = torch.linspace(.2,.6,9,dtype=f.dtype)
    moments = torch.zeros((*f.shape,2),dtype=f.dtype)
    # For the centred linear taper the first x moment is its width slope / 12.
    moments[4,:,0] = .05/12
    fixed = estimate_band_normal(f,moments,tolerance=.01)[1]
    normal,local = estimate_band_normal(f,moments,tolerance=.01,local_tangent=True)
    assert not fixed[4,4] and local[4,4]
    assert abs(float(normal[4,4,1])) == pytest.approx(1.)


def test_mixed_plane_transport_preserves_area_and_physical_centroid():
    from tensorfvm.vof_plic import translate_periodic_moments

    f = torch.zeros((9,11),dtype=torch.float64)
    f[4,5] = .3
    m = torch.zeros((*f.shape,2),dtype=f.dtype)
    m[4,5] = m.new_tensor([.018,-.024])
    j,i = torch.meshgrid(torch.arange(9),torch.arange(11),indexing="ij")
    centres = torch.stack((i+.5,j+.5),dim=-1)
    original = (centres*f[...,None]+m).sum((0,1))
    after,new = translate_periodic_moments(f,m,-.32,.46)
    assert float(after.sum()) == pytest.approx(.3,abs=2e-15)
    expected = original+.3*m.new_tensor([-.32,.46])
    torch.testing.assert_close((centres*after[...,None]+new).sum((0,1)),expected,atol=2e-14,rtol=0.)
    shifted,shifted_m = translate_periodic_moments(f,m,2.,-1.)
    torch.testing.assert_close(shifted_m,torch.roll(m,(-1,2),(0,1)),atol=2e-15,rtol=0.)
    torch.testing.assert_close(shifted,torch.roll(f,(-1,2),(0,1)),atol=2e-15,rtol=0.)
    m[4,5,0] = .3
    with pytest.raises(ValueError,match="attainable"):
        translate_periodic_moments(f,m,.2,0.)


def test_arbitrary_moment_remap_retains_an_exact_oblique_band_without_supplied_normals():
    from scripts.verify_plic_band_transport import reference
    from tensorfvm.vof_plic import translate_periodic_moments

    f,m,_ = reference(12,(2,-1),.25,(0.,0.))
    for _ in range(4):
        f,m = translate_periodic_moments(f,m,-.25,.375)
    exact,em,_ = reference(12,(2,-1),.25,(-1.,1.5))
    torch.testing.assert_close(f,exact,atol=1e-13,rtol=0.)
    torch.testing.assert_close(m,em,atol=1e-13,rtol=0.)


@pytest.mark.parametrize("axis", [0,1])
def test_geometric_shear_integrates_opposed_streams_on_each_face(axis):
    from scripts.verify_plic_moment_shear import measure
    result = measure((2,-1),.25,axis,"opposed")
    assert result["max_fraction_error"] < 1.e-13
    assert result["max_moment_error"] < 1.e-13
    assert abs(result["total_area_error"]) < 1.e-12


def test_wrapped_moment_flux_counts_multiple_integer_crossings():
    from tensorfvm.vof_plic import translate_periodic_moments
    f = torch.zeros((3,4),dtype=torch.float64)
    f[1,3] = .4
    m = torch.zeros((*f.shape,2),dtype=f.dtype)
    m[1,3,:] = m.new_tensor([.015,-.02])
    ledger = {}
    a,b = translate_periodic_moments(f,m,9.,-7.,flux_ledger=ledger)
    assert ledger["periodic_crossings"].tolist() == pytest.approx([1.2,-.8])
    torch.testing.assert_close(a,torch.roll(f,(-7,9),(0,1)),atol=1e-15,rtol=0.)
    torch.testing.assert_close(b,torch.roll(m,(-7,9),(0,1)),atol=2e-15,rtol=0.)


@pytest.mark.parametrize("axis", [0,1])
def test_sheared_general_moments_obey_integrated_velocity_and_boundary_flux(axis):
    from tensorfvm.vof_plic import shear_periodic_moments

    f = torch.full((7,7),.27,dtype=torch.float64)
    m = torch.zeros((*f.shape,2),dtype=f.dtype)
    m[...,0],m[...,1] = .014,-.009
    edges = torch.linspace(-.3,.65,8,dtype=f.dtype)
    j,i = torch.meshgrid(torch.arange(7),torch.arange(7),indexing="ij")
    centres = torch.stack((i+.5,j+.5),dim=-1)
    expected = ((centres*f[...,None])+m).sum((0,1))
    row = j if axis==1 else i
    expected[1-axis] += (f*edges[row] + (m[...,axis]+.5*f)*edges.diff()[row]).sum()
    ledger = {}
    a,b = shear_periodic_moments(f,m,edges,axis=axis,flux_ledger=ledger)
    observed = (centres*a[...,None]+b).sum((0,1))+7*ledger["periodic_crossings"]
    torch.testing.assert_close(observed,expected,atol=2.e-13,rtol=0.)
    assert float(a.sum()) == pytest.approx(float(f.sum()),abs=1.e-13)


def test_phase_face_transfer_integrates_counterflow_donor_area_and_both_moments():
    from scripts.verify_plic_moment_face_flux import measure
    result = measure()
    assert result["opposed_faces_per_axis"] >= 64
    for run in result["runs"]:
        assert max(run[k] for k in ("max_area_error","max_normal_moment_error","max_tangent_moment_error")) < 1.e-13


def test_closed_moment_direction_inversion_on_both_sides_of_cut_transition():
    from tensorfvm.vof_plic import cut_centered_moments,moment_aligned_normal

    fractions=torch.tensor([1e-7,.001,.12,.3,.499,.83,.9999],dtype=torch.float64)
    transition=2.*torch.minimum(fractions,1.-fractions)
    slopes=torch.stack((transition*(1.-1e-9),transition,transition*(1.+1e-9),
                        torch.zeros_like(transition),torch.ones_like(transition)),dim=1).clamp_max(1.)
    f=fractions[:,None].expand_as(slopes)
    for sign in (-1.,1.):
        for axis in (0,1):
            n=torch.stack((torch.ones_like(slopes),sign*slopes),dim=-1).roll(axis,dims=-1)
            n=torch.nn.functional.normalize(n,dim=-1)
            for normal in (n,-n):
                m=cut_centered_moments(f,normal)
                result=moment_aligned_normal(f,m,torch.ones_like(normal))
                torch.testing.assert_close(result,normal,rtol=2e-12,atol=2e-12)


@pytest.mark.parametrize("x,y", [(.3,.8),(-.3,.8),(.3,-.8),(-1.,-1.),(1.,0.),(0.,0.)])
def test_moment_remap_face_transfers_match_cell_change_and_periodic_wrap(x,y):
    from tensorfvm.vof_plic import cut_centered_moments, translate_periodic_moments

    rng = torch.Generator().manual_seed(522)
    f = torch.rand((8,7),dtype=torch.float64,generator=rng)
    normal = torch.randn((8,7,2),dtype=f.dtype,generator=rng)
    # Vary the mixture from donor to donor so applying its weight after
    # crediting the second face of a corner would violate local balance.
    m = cut_centered_moments(f,normal)*torch.rand((8,7,1),dtype=f.dtype,generator=rng)
    ledger = {}
    gas,_ = translate_periodic_moments(f,m,x,y,flux_ledger=ledger,face_fluxes=True)
    gx,gy = ledger["gas_flux_x"],ledger["gas_flux_y"]
    torch.testing.assert_close(f-gas,gx.diff(dim=1)+gy.diff(dim=0),rtol=0.,atol=5.e-14)
    torch.testing.assert_close(gx[:,0],gx[:,-1])
    torch.testing.assert_close(gy[0],gy[-1])
    torch.testing.assert_close(torch.stack((gx[:,0].sum(),gy[0].sum())), ledger["periodic_crossings"])
    for flux,d in ((gx,x),(gy,y)):
        assert flux.min() >= min(0.,d)-1.e-14 and flux.max() <= max(0.,d)+1.e-14


def test_moment_remap_partitions_triangle_in_diagonal_crossing():
    from tensorfvm.vof_plic import translate_periodic_moments

    f = torch.zeros((6,6),dtype=torch.float64)
    f[2,2] = .5
    m = torch.zeros((*f.shape,2),dtype=f.dtype)
    # The upper-left triangle y>x crosses the top face first everywhere.
    m[2,2] = f.new_tensor([-1/12,1/12])
    ledger={}
    translate_periodic_moments(f,m,1.,1.,detect_bands=False,flux_ledger=ledger,face_fluxes=True)
    gx,gy=ledger["gas_flux_x"],ledger["gas_flux_y"]
    assert float(gy[3,2]) == pytest.approx(.5)
    assert float(gx[3,3]) == pytest.approx(.5)
    assert float(gx[2,3]) == pytest.approx(0.,abs=1.e-14)
    assert float(gy[3,3]) == pytest.approx(0.,abs=1.e-14)


@pytest.mark.parametrize("axis", [0,1])
def test_opposed_shear_face_volumes_match_independent_polygon_clips(axis):
    from scripts.verify_plic_moment_shear import measure

    row = measure((2,-1),.75,axis,"opposed")
    for key in ("max_positive_face_error","max_negative_face_error","max_positive_liquid_error","max_cell_balance_error"):
        assert row[key] < 2.e-12


def test_equal_opposed_shear_has_nonzero_throughput_and_zero_net_transfer():
    from tensorfvm.vof_plic import shear_periodic_moments

    f=torch.ones(3,7,dtype=torch.float64)
    m=f.new_zeros((*f.shape,2))
    ledger={}
    new,first=shear_periodic_moments(f,m,[-1.,1.,-1.,1.],flux_ledger=ledger,face_fluxes=True)
    torch.testing.assert_close(new,f)
    torch.testing.assert_close(first,m)
    torch.testing.assert_close(ledger["gas_positive_x"],f.new_full((3,8),.25))
    torch.testing.assert_close(ledger["gas_flux_x"],f.new_zeros((3,8)))
    torch.testing.assert_close(ledger["liquid_positive_x"],torch.zeros_like(ledger["gas_flux_x"]))
    with pytest.raises(ValueError,match="one cell"):
        shear_periodic_moments(f,m,[2.,0.,0.,0.],flux_ledger={},face_fluxes=True)


@pytest.mark.parametrize("angle", [0., .32, -.32])
def test_rigid_rotation_transports_physical_centroid_on_rectangular_cells(angle):
    import math
    from tensorfvm.vof_plic import rotate_periodic_moments

    gas = torch.zeros((18,24),dtype=torch.float64)
    gas[9,13]=1.
    m=gas.new_zeros((*gas.shape,2))
    pivot=(10.5,8.5)
    dx,dy=1.,1.5
    ledger={}
    a,b=rotate_periodic_moments(gas,m,angle,pivot,cell_size=(dx,dy),flux_ledger=ledger)
    y,x=torch.meshgrid(torch.arange(18,dtype=a.dtype)+.5-pivot[1],
                       torch.arange(24,dtype=a.dtype)+.5-pivot[0],indexing="ij")
    actual=torch.stack((dx*(x*a+b[...,0]).sum(),dy*(y*a+b[...,1]).sum()))
    c,s=math.cos(angle),math.sin(angle)
    torch.testing.assert_close(actual,a.new_tensor([3*c-1.5*s,3*s+1.5*c]),rtol=0.,atol=1.e-8)
    torch.testing.assert_close(a-gas,-ledger["gas_flux_x"].diff(dim=1)-ledger["gas_flux_y"].diff(dim=0),atol=2.e-14,rtol=0.)
    if angle==0.:
        assert ledger["shear_steps"]==0
        torch.testing.assert_close(a,gas)
        torch.testing.assert_close(b,m)


def test_uniform_residual_preserves_exact_moments_and_transverse_flux():
    from tensorfvm.vof_plic import moment_face_transfers, translate_periodic_moments

    f=torch.zeros((5,7),dtype=torch.float64)
    f[2,3]=.4
    m=f.new_zeros((*f.shape,2))
    m[2,3,0]=-.06
    # Half of a left-aligned strip of width .4 plus a constant density .2.
    # On the rightmost quarter strip only the constant background contributes.
    ledger={}
    new,first=translate_periodic_moments(f,m,.25,0.,uniform_residual=True,detect_bands=False,
                                        flux_ledger=ledger,face_fluxes=True)
    assert new[2,4].item()==pytest.approx(.05)
    assert first[2,4,0].item()==pytest.approx(-.05*.375)
    assert ledger["gas_flux_x"][2,4].item()==pytest.approx(.05)
    stream=moment_face_transfers(f,m,f.new_full((5,8,2),.25),axis=1,
                                 uniform_residual=True,detect_bands=False)
    assert stream["positive"][2,3].item()==pytest.approx(.05)
    assert stream["positive_donor_moment"][2,3,0].item()==pytest.approx(.05*.375)
    unchanged,first=translate_periodic_moments(f,m,0.,0.,uniform_residual=True,detect_bands=False)
    torch.testing.assert_close(unchanged,f)
    torch.testing.assert_close(first,m)

@pytest.mark.parametrize("complement", [False, True])
def test_length_weighted_gravity_elevation_integrates_oblique_facets(complement):
    from tensorfvm.vof_plic import interface_height_offsets
    # y = 0.6 x + 0.35 in cell coordinates. Integrate its clipped column
    # height exactly via the antiderivative of clamp(y, 0, 1).
    x = torch.arange(10, dtype=torch.float64)
    j = torch.arange(7, dtype=x.dtype)[:, None]
    z = .6*x + .35 - j
    primitive = (z.clamp_min(0).square() - (z-1).clamp_min(0).square()) / 1.2
    alpha = primitive.diff(dim=1).clamp(0., 1.)
    if complement:
        alpha = 1. - alpha
    dx, dy = .31, .17
    horizontal, vertical = interface_height_offsets(alpha, dy, dx=dx, length_weighted=True, method="elvira")
    # Across x=3, the two pieces run from y=2 to 2.75 in row 2.
    assert float(horizontal[2, 2]) == pytest.approx((2.375 - 2.5)*dy, abs=2.e-13)
    # Across y=2 at column 2 the pieces span y=1.55 to 2.15.
    assert float(vertical[1, 2]) == pytest.approx((1.85 - 2.)*dy, abs=2.e-13)


def test_gravity_facet_weights_use_physical_length_on_rectangular_cells(monkeypatch):
    import tensorfvm.vof_plic as plic

    # A horizontal segment y=1/4 followed by the diagonal x+y=1.
    # Their elevations relative to the horizontal-velocity face are -dy/4 and zero.
    alpha = torch.tensor([[.25, .5]], dtype=torch.float64)
    normal = alpha.new_tensor([[[0., 1.], [1., 1.]]])
    cut = alpha.new_tensor([[.25, 1.]])
    monkeypatch.setattr(plic, "reconstruct", lambda *args, **kwargs: (normal, cut))
    dx, dy = .12, .36
    offset, _ = plic.interface_height_offsets(alpha, dy, dx=dx, length_weighted=True)
    expected = -.25*dy*dx/(dx + (dx**2 + dy**2)**.5)
    assert float(offset[0, 0]) == pytest.approx(expected, abs=1.e-15)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("count", [1, 2, 3, 7, 16, 64])
def test_subface_flux_matches_piecewise_constant_profile_integral(axis, count):
    from scripts.verify_quadratic_subface_flux import measure, primitive

    expected = dict(liquid_positive=0., gas_positive=0., gas_flux=0.)
    for i in range(count):
        lo, hi = i/count, (i+1)/count
        speed = (primitive(hi)-primitive(lo))*count
        wet = max(0., min(.3, hi) - lo)
        dry = hi-lo-wet
        expected["liquid_positive"] += max(speed, 0.)*wet
        expected["gas_positive"] += max(speed, 0.)*dry
        expected["gas_flux"] += speed*dry
    result = measure(count, axis)
    assert result["computed"] == pytest.approx(expected, abs=2.e-14, rel=0)
    if count == 64:
        assert max(result["absolute_errors"].values()) < 7.e-6


def test_subface_validation_applies_cfl_to_each_strip():
    a = torch.ones((3, 4), dtype=torch.float64)*.5
    u, v = a.new_zeros((3, 5, 4)), a.new_zeros((4, 4, 4))
    u[1, 2] = torch.tensor([-1.1, 0., 0., 1.1])
    with pytest.raises(ValueError, match="CFL"):
        advect_plic(a, u, v, 1., 1., 1., subface_velocities=True)
    with pytest.raises(ValueError, match="strip count"):
        advect_plic(a, u, v[..., :2], .1, 1., 1., subface_velocities=True)


@pytest.mark.parametrize("axis", ["x","y"])
def test_quadratic_profile_transport_resolves_both_stagnation_points(axis):
    from scripts.verify_quadratic_subface_flux import measure

    result = measure(1, axis, quadratic=True)
    assert max(result["absolute_errors"].values()) < 1.e-15


def test_quadratic_profile_integrates_oblique_donor_planes():
    import numpy as np
    from scipy.integrate import quad
    from tensorfvm.vof_plic import _quadratic_face_transfer

    p = np.array([.8, -.8*(.23+.74), .8*.23*.74])
    samples = torch.tensor(np.polyval(p, [0., .5, 1.]), dtype=torch.float64)
    for normal in ((.4,-.6), (-.8,.2), (0.,1.), (1.,0.)):
        for cut in (-.2, .04, .5, 1.):
            for forward in (False, True):
                nx, ny = normal
                intercept = cut-nx if forward else cut
                along = -nx if forward else nx
                def width(y):
                    return max(0., np.polyval(p, y))
                def wet(y):
                    w = width(y)
                    level = intercept-ny*y
                    if along == 0.:
                        return w if level >= 0. else 0.
                    intersection = min(w, max(0., level/along))
                    return intersection if along > 0. else w-intersection
                levels = [.23,.74]
                if ny:
                    levels.append(intercept/ny)
                for root in np.roots(along*p+np.array([0., ny, -intercept])):
                    if np.isreal(root):
                        levels.append(float(root.real))
                points = sorted(x for x in levels if 0 < x < 1)
                liquid,total = _quadratic_face_transfer(samples, samples.new_tensor(normal),
                                                        samples.new_tensor(cut), forward=forward)
                assert liquid.item() == pytest.approx(quad(wet, 0, 1, points=points)[0], abs=1e-14)
                assert total.item() == pytest.approx(quad(width, 0, 1, points=points)[0], abs=1e-14)


def test_quadratic_profile_checks_cfl_at_interior_extremum():
    alpha = torch.ones((4, 3), dtype=torch.float64)*.3
    u, v = alpha.new_zeros((4, 4, 3)), alpha.new_zeros((5, 3, 3))
    y = alpha.new_tensor([0., .5, 1.])
    u[1,1] = 1.01-.2*(y-.25).square()
    assert u.max() < 1.
    with pytest.raises(ValueError, match="CFL"):
        advect_plic(alpha, u, v, 1., 1., 1., quadratic_face_flux=True)
    ledger = {}
    advect_plic(alpha, u, v, .5, 1., 1., quadratic_face_flux=True, flux_ledger=ledger)
    assert ledger["peak_courant_x"].max().item() == pytest.approx(.505)


def test_nested_gas_overlap_detects_structure_hidden_by_restriction():
    from tensorfvm.vof_plic import common_gas_fraction, nested_common_gas_fraction

    coarse = torch.tensor([[0., .5, 1.]]*3, dtype=torch.float64)
    # Each parent contains 3 x 2 children. In the middle column the fine
    # and coarse gas occupy opposite horizontal halves of the same cell.
    fine = torch.tensor([[0., 0., 1., 0., 1., 1.]]*9, dtype=torch.float64)
    averaged = fine.reshape(3, 3, 3, 2).mean(dim=(1, 3))
    torch.testing.assert_close(averaged, coarse)
    assert common_gas_fraction(coarse, averaged)[1, 1] == pytest.approx(.5)
    shared = nested_common_gas_fraction(coarse, fine)
    torch.testing.assert_close(shared, torch.tensor([[1., 0., 0.]]*3, dtype=torch.float64))
    torch.testing.assert_close(nested_common_gas_fraction(coarse.T, fine.T), shared.T)


def test_nested_intersection_reduces_to_same_grid_and_rejects_unaligned_counts():
    from tensorfvm.vof_plic import common_gas_fraction, nested_common_gas_fraction

    rng = torch.Generator().manual_seed(815)
    a, b = [torch.rand(7, 5, generator=rng, dtype=torch.float64) for _ in range(2)]
    torch.testing.assert_close(nested_common_gas_fraction(a, b), common_gas_fraction(a, b), rtol=0., atol=5.e-14)
    with pytest.raises(ValueError, match="integer refinement"):
        nested_common_gas_fraction(a, b.repeat(2, 2)[:-1])


def test_restricted_moments_recover_parent_centroid_and_opposed_half():
    from tensorfvm.vof_plic import nested_common_gas_fraction, restrict_centered_moments

    fine = torch.tensor([[0., 0., 1., 0., 1., 1.]]*9, dtype=torch.float64)
    gas, moments = restrict_centered_moments(1.-fine, torch.zeros((*fine.shape, 2)), (3, 2))
    assert moments[1, 1, 0] == pytest.approx(.125)
    assert moments[..., 1].abs().max() < 1.e-14
    shared = nested_common_gas_fraction(1.-gas, fine, coarse_gas_moments=moments)
    torch.testing.assert_close(shared, gas)


def test_restrict_oblique_moments_exactly_on_rectangular_children():
    from tensorfvm.vof_plic import cut_area, cut_centered_moments, restrict_centered_moments

    x = torch.arange(8, dtype=torch.float64)[None, :]
    y = torch.arange(9, dtype=torch.float64)[:, None]
    ax, ay, cut = .7, -.43, .84
    parent_norm = torch.tensor([ax, ay], dtype=torch.float64).expand(3, 4, 2)
    parent_cut = cut-ax*x[:, :4]-ay*y[:3]
    expected = cut_area(ax, ay, parent_cut)
    child_norm = torch.tensor([ax/2, ay/3], dtype=torch.float64).expand(9, 8, 2)
    fractions = cut_area(ax/2, ay/3, cut-ax*x/2-ay*y/3)
    coarse, moments = restrict_centered_moments(fractions, cut_centered_moments(fractions, child_norm), (3, 2))
    torch.testing.assert_close(coarse, expected, rtol=0, atol=5.e-15)
    torch.testing.assert_close(moments, cut_centered_moments(expected, parent_norm), rtol=0, atol=5.e-15)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_centred_band_recovers_two_interior_gas_stripes_on_nested_grid(sign):
    from tensorfvm.vof_plic import nested_band_gas_fraction

    fine = torch.tensor([[1., 0., 0., 1.]*3]*6, dtype=torch.float64)
    gas = torch.full((2, 3), .5, dtype=fine.dtype)
    normal = torch.zeros((*gas.shape, 2), dtype=gas.dtype)
    normal[..., 0] = sign
    shared = nested_band_gas_fraction(gas, normal, torch.zeros_like(gas), fine)
    torch.testing.assert_close(shared, gas, atol=1.e-14, rtol=0.)
    opposite = nested_band_gas_fraction(gas, normal, torch.zeros_like(gas), 1.-fine)
    torch.testing.assert_close(opposite, torch.zeros_like(gas), atol=1.e-14, rtol=0.)


def test_centroid_fit_recovers_line_with_unequal_areas_and_falls_back_on_isotropy():
    from tensorfvm.vof_plic import centroid_band_normal

    f = torch.zeros((3, 3), dtype=torch.float64)
    f[1] = torch.tensor([.03, .08, .05])
    moments = torch.zeros((3, 3, 2), dtype=f.dtype)
    moments[1, :, 1] = f[1]*torch.tensor([-.2, 0., .2], dtype=f.dtype)
    backup = torch.zeros_like(moments)
    backup[..., 0] = 1.
    normal, valid = centroid_band_normal(f, moments, backup)
    tangent = torch.tensor([1., .2], dtype=f.dtype)
    assert valid[1,1] and abs(float(normal[1,1] @ tangent)) < 2.e-15
    normal, valid = centroid_band_normal(torch.ones_like(f), torch.zeros_like(moments), backup)
    assert not valid[1,1]
    torch.testing.assert_close(normal[1,1], backup[1,1])


@pytest.mark.parametrize("uniform", [False, True])
def test_centroid_transport_mixture_closes_area_and_both_first_moments(uniform):
    from tensorfvm.vof_plic import _centroid_transport_regions, cut_area, cut_centered_moments

    rng = torch.Generator().manual_seed(300)
    fraction = torch.rand((12, 9), generator=rng, dtype=torch.float64)
    n = torch.randn((12, 9, 2), generator=rng, dtype=fraction.dtype)
    target = cut_centered_moments(fraction, n)*torch.rand((12, 9, 1), generator=rng, dtype=fraction.dtype)
    area = torch.zeros_like(fraction)
    moments = torch.zeros_like(target)
    for normal, lo, hi, weight in _centroid_transport_regions(fraction, target, uniform):
        assert ((weight >= 0.) & (weight <= 1.)).all()
        outer = cut_area(*normal.unbind(-1), hi)
        inner = cut_area(*normal.unbind(-1), lo)
        area += (outer-inner)*weight
        moments += (cut_centered_moments(outer,normal)-cut_centered_moments(inner,normal))*weight[...,None]
    torch.testing.assert_close(area, fraction, atol=4.e-14, rtol=0.)
    torch.testing.assert_close(moments, target, atol=4.e-14, rtol=0.)


def test_centroid_band_transport_integrates_counterflow_through_a_thin_ribbon():
    from tensorfvm.vof_plic import moment_face_transfers

    f = torch.zeros((3,5), dtype=torch.float64)
    f[1] = .3
    m = torch.zeros((*f.shape,2), dtype=f.dtype)
    d = torch.zeros((3,6,2), dtype=f.dtype)
    d[1,:,0], d[1,:,1] = -.5, .5
    flux = moment_face_transfers(f,m,d,axis=1,centroid_bands=True)
    for sign, direction in (("positive",1.), ("negative",-1.)):
        expected = .15**2/2
        torch.testing.assert_close(flux[sign][1], torch.full((4,), expected, dtype=f.dtype), atol=1.e-14, rtol=0.)
        vector = f.new_tensor([direction*(expected/2-.15**3/6), direction*.15**3/3])
        torch.testing.assert_close(flux[sign+"_donor_moment"][1], vector.expand(4,2), atol=1.e-14, rtol=0.)


def test_rectangular_cell_reconstruction_keeps_the_unit_cell_plane():
    from scripts.verify_plic_rectangular_plane import measure
    for spacing in ((.375,.125),(.125,.375)):
        for sign in (-1,1):
            row=measure(*spacing,sign,.65)
            assert row["errors"]["youngs"]["max_face_fraction_error"] < 1e-12
            assert row["errors"]["youngs"]["max_physical_angle_error_deg"] < 1e-10
            assert row["errors"]["physical_gradient_as_cell_plane"]["max_face_fraction_error"] > .05



def test_absolute_residual_normal_with_one_perturbed_neighbour():
    from scripts.verify_plic_single_neighbour_error import fractions
    from tensorfvm.vof_plic import reconstruct

    angle = math.radians(30.)
    field = fractions(angle, .25)
    field[1, 2] += .2
    normal, _ = reconstruct(field, method="elvira_l1")
    expected = field.new_tensor([math.cos(angle), math.sin(angle)])
    torch.testing.assert_close(normal[2, 2], expected, atol=2.e-14, rtol=0.)
    reflected, _ = reconstruct(field.flip((1,)), method="elvira_l1")
    torch.testing.assert_close(reflected[2, 2], expected * field.new_tensor([-1., 1.]),
                               atol=2.e-14, rtol=0.)
