"""Regression tests for the Richtmyer--Meshkov impulsive-model reference.

Anchor: BENCH-FVM-RM-INSTABILITY (m31946, solver-correction R1).

Two physics bugs were present in the benchmark reference computation
(``benchmarks/FVM-RM-INSTABILITY/run.py::compute_reference``) and in the
library anchor ``tensorfvm.compressible.cases.rm_analytic``:

1. Post-shock (behind-shock) gas velocity.  A normal shock of speed
   ``D`` moving into stationary gas satisfies the Rankine--Hugoniot mass
   balance ``rho1*D = rho2*(D - u2)``, hence ``u2 = D*(1 - rho1/rho2)``.
   The buggy code used ``u2 = D*rho1/rho2`` (the co-moving part only),
   over-stating the post-shock velocity.

2. Richtmyer compression factor.  Richtmyer (1960) eq. (2.5) gives
   ``a0+ = a0*(1 - u*/D_t)`` where ``D_t`` is the *incident* shock speed
   (the Mach-1.5 shock in the light gas) and ``u*`` is the post-shock
   interface velocity from the exact Riemann solution.  The buggy code
   used the *transmitted* shock speed in the heavy gas
   (``ExactRiemann.shock_speed_r()``) in place of ``D_t``.

These tests pin the corrected physics so the bugs cannot regress.  They are
written against the benchmark's own ``compute_reference`` so that a
regression in the case implementation is caught directly.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from tensorfvm.compressible import ExactRiemann
from tensorfvm.compressible.cases import normal_shock_state

# ---------------------------------------------------------------------------
# Load the benchmark's compute_reference directly from the case directory so
# the regression test exercises the *actual* case implementation.
# ---------------------------------------------------------------------------
_BENCH_DIR = (
    Path(__file__).resolve().parent.parent
    / "benchmarks" / "FVM-RM-INSTABILITY"
)
_spec = importlib.util.spec_from_file_location(
    "rm_instability_run", _BENCH_DIR / "run.py")
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)
compute_reference = _run.compute_reference

# Benchmark parameters (mirrors benchmarks/FVM-RM-INSTABILITY/case.json).
_PARAMS = {
    "lx": 1.0, "ly": 0.2, "nx": 800, "ny": 1, "cfl": 0.4,
    "p_0": 101325.0, "mach": 1.5, "order": 2, "t_end": 0.0005,
    "limiter": "mc", "rho_air": 1.18, "rho_sf6": 6.14,
    "amplitude": 0.01, "flux_mode": "gfm", "gamma_air": 1.4,
    "gamma_sf6": 1.09, "wavenumber": 10.0, "interface_x0": 0.5,
}


def _shock_and_star():
    """Independent re-derivation of the post-shock state and Riemann star."""
    g = _PARAMS["gamma_air"]
    mach = _PARAMS["mach"]
    p0 = _PARAMS["p_0"]
    rho1 = _PARAMS["rho_air"]
    rho_sf6 = _PARAMS["rho_sf6"]
    g_sf6 = _PARAMS["gamma_sf6"]

    post = normal_shock_state(g, mach, rho=rho1, p=p0)
    D = post["shock_speed"]                      # incident shock speed
    # RH mass balance: u2 = D*(1 - rho1/rho2)
    u2_expected = D * (1.0 - rho1 / post["rho"])
    riem = ExactRiemann(post["rho"], post["u"], post["p"], g,
                        rho_sf6, 0.0, p0, g_sf6)
    p_star, u_star = riem.solve()
    return post, D, u2_expected, riem, float(p_star), float(u_star)


def test_post_shock_velocity_uses_rh_mass_balance():
    """u2 must equal D*(1-rho1/rho2), not D*rho1/rho2 (bug #1)."""
    post, D, u2_expected, *_ = _shock_and_star()
    buggy = D * (_PARAMS["rho_air"] / post["rho"])
    # The two formulas differ by a wide margin; pin the correct one.
    assert u2_expected == pytest.approx(post["u"], rel=1e-12)
    assert u2_expected != pytest.approx(buggy, rel=0.05)
    # Sanity: post-shock gas moves slower than the shock, faster than 0.
    assert 0.0 < u2_expected < D


def test_richtmyer_compression_uses_incident_shock_speed():
    """a0+ = a0*(1 - u*/D_incident), not the transmitted shock speed (bug #2)."""
    post, D, _, riem, p_star, u_star = _shock_and_star()
    a0 = _PARAMS["amplitude"]
    d_transmitted = float(riem.shock_speed_r())
    a0_correct = a0 * (1.0 - u_star / D)
    a0_buggy = a0 * (1.0 - u_star / d_transmitted)
    # The incident and transmitted speeds are very different, so the two
    # candidate amplitudes are distinguishable.
    assert a0_correct != pytest.approx(a0_buggy, rel=0.05)
    # The corrected reference must use the incident shock speed.
    ref = compute_reference(_PARAMS)
    assert ref["post_shock_amplitude"] == pytest.approx(a0_correct, rel=1e-9)
    assert ref["d_t"] == pytest.approx(D, rel=1e-12)


def test_reference_matches_richtmyer_impulsive_model():
    """Full reference vector is self-consistent with the impulsive model."""
    post, D, _, riem, p_star, u_star = _shock_and_star()
    a0 = _PARAMS["amplitude"]
    ly = _PARAMS["ly"]
    rho_sf6_post = float(riem.density_star_r())

    a0_post = a0 * (1.0 - u_star / D)
    atwood = (rho_sf6_post - post["rho"]) / (rho_sf6_post + post["rho"])
    k = 2.0 * math.pi / ly
    growth = k * a0_post * atwood * u_star

    ref = compute_reference(_PARAMS)
    assert ref["post_shock_amplitude"] == pytest.approx(a0_post, rel=1e-9)
    assert ref["post_shock_atwood"] == pytest.approx(atwood, rel=1e-9)
    assert ref["linear_growth_rate"] == pytest.approx(growth, rel=1e-9)
    assert ref["u_star"] == pytest.approx(u_star, rel=1e-9)
    assert ref["p_star"] == pytest.approx(p_star, rel=1e-9)


def test_reference_amplitude_within_band_of_literature():
    """The corrected a0+ lands near the Richtmyer-1960 literature value.

    The case.json literature anchor is 0.0082 m; the corrected impulsive
    model gives ~0.00698 m (within the 15 % gate).  The *buggy* transmitted
    -shock-speed formula gives ~0.00344 m, far outside the gate.  This pins
    the corrected value so the bug cannot silently regress.
    """
    ref = compute_reference(_PARAMS)
    lit = 0.0082
    assert abs(ref["post_shock_amplitude"] - lit) / lit <= 0.15
    # And explicitly *not* the buggy transmitted-shock value.
    assert ref["post_shock_amplitude"] > 0.005
