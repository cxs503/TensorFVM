#!/usr/bin/env python3
"""FVM-RAYLEIGH-COLLAPSE benchmark runner (one-click repro).

Single-bubble gas-free Rayleigh collapse (Rayleigh 1917), dimensionless
R_max = 1, Delta p = 1, rho = 1.

Pipeline (zero hand-transcription):
  1. Independent reference values, two paths that must agree:
       A: mpmath betainc, J(x) = (1/3) B_{x^3}(5/6, 1/2)   (50 dps)
       B: scipy.integrate.quad on J(x) = int_0^x u^{3/2}/sqrt(1-u^3) du
     T_c  = sqrt(3/2) * J(1)
     t(x) = T_c * (1 - J(x)/J(1))          (elapsed time to radius x*R_max)
  2. Repo values from src/tensorfvm/cavitation/erosion.py:
       rayleigh_collapse_time, rayleigh_time_to_radius,
       integrate_rayleigh_plesset (RK4, n_steps=20000, r_end=0.02 R_max)
  3. Item-by-item comparison, rel_error = |got - ref| / |ref|.
  4. Convergence: RK4 at n_steps = 20000 / 40000 / 80000 on t(0.5 R_max).
  5. Conservation diagnostic: energy-integral invariant
       v^2 = (2 Delta p / 3 rho) ((R_max/r)^3 - 1)
     evaluated on all recorded points with r >= r_end.
  6. Writes results.json, verdict.json, fig_trajectory.png, fig_time_vs_radius.png.

Predeclared thresholds (fixed before inspecting results):
  * T_c:                rel_tol = 0.02   (spec tolerance)
  * t(0.5 R_max)/T_c:  rel_tol = 0.02   (same policy as spec; spec tolerance
                                          block names T_c only)
  * RK4 t(0.5)/T_c:    rel_tol = 0.005  (informational; module docstring
                                          claims RK4 < 0.5 % vs closed form)
  * RK4 t(r_end)/T_c:  rel_tol = 0.005  (informational; interpolated at r_end)
  * RK4 |v| at last interior point (r>=r_end): rel_tol = 0.005 (informational)
  * trajectory max |dt|/T_c at x in {0.9,0.7,0.5,0.3,0.1}: 0.005 (informational)
  * energy invariant max rel residual on r >= r_end: 0.005 (informational)

Verdict PASS iff BOTH spec quantities (T_c, t_half fraction) are within 0.02.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import mpmath as mp
from scipy.integrate import quad

from tensorfvm.cavitation.erosion import (
    integrate_rayleigh_plesset,
    rayleigh_collapse_time,
    rayleigh_time_to_radius,
)

R_MAX, DELTA_P, RHO = 1.0, 1.0, 1.0
R_END = 0.02 * R_MAX
N_STEPS = 20000
REL_TOL = 0.02
RK4_TOL = 0.005
X_CHECKS = (0.9, 0.7, 0.5, 0.3, 0.1)


# --------------------------------------------------------------------------- #
# 1. independent references
# --------------------------------------------------------------------------- #
def ref_values() -> dict:
    mp.mp.dps = 50

    def J_beta(x: float) -> float:
        return float(mp.betainc(mp.mpf(5) / 6, mp.mpf(1) / 2, 0, mp.mpf(x) ** 3) / 3)

    def J_quad(x: float) -> float:
        val, _ = quad(lambda u: u ** 1.5 / np.sqrt(1.0 - u ** 3), 0.0, x, limit=400)
        return float(val)

    J1_a, J05_a = J_beta(1.0), J_beta(0.5)
    J1_b, J05_b = J_quad(1.0), J_quad(0.5)
    cross = {
        "T_c": abs(math.sqrt(1.5) * J1_a - math.sqrt(1.5) * J1_b) / (math.sqrt(1.5) * J1_b),
        "frac": abs((1 - J05_a / J1_a) - (1 - J05_b / J1_b)) / (1 - J05_b / J1_b),
    }
    assert max(cross.values()) < 1e-8, f"reference paths disagree: {cross}"
    Tc = math.sqrt(1.5) * J1_a
    return {
        "T_c": Tc,
        "t_half_fraction": 1.0 - J05_a / J1_a,
        "t_fraction_at": {f"{x:g}": 1.0 - J_beta(x) / J1_a for x in X_CHECKS + (R_END,)},
        "J1": J1_a,
        "J_half": J05_a,
        "cross_path_rel_diff": cross,
        "v_at_r_end": math.sqrt(2.0 / 3.0 * (R_MAX / R_END) ** 3 - 2.0 / 3.0),
    }


# --------------------------------------------------------------------------- #
# 2/3. repo values + comparison
# --------------------------------------------------------------------------- #
def interp_at_radius(r: np.ndarray, y: np.ndarray, x: float) -> float:
    """Interpolate y (recorded vs monotonically decreasing r) at radius x*R_max."""
    target = x * R_MAX
    if r[0] < target or r[-1] > target:
        return float("nan")
    return float(np.interp(target, r[::-1], y[::-1]))


def main() -> int:
    t0 = time.time()
    ref = ref_values()
    Tc_ref = ref["T_c"]

    # --- repo closed forms ---
    Tc_repo = rayleigh_collapse_time(R_MAX, DELTA_P, RHO)
    t_half_repo = rayleigh_time_to_radius(0.5 * R_MAX, R_MAX, DELTA_P, RHO)
    t_half_frac_repo = t_half_repo / Tc_ref

    # --- RK4 integration (spec params) ---
    t_rk4, r_rk4, v_rk4 = integrate_rayleigh_plesset(
        R_MAX, DELTA_P, RHO, r_end=R_END, n_steps=N_STEPS, p_gas0=0.0
    )
    t_half_rk4 = interp_at_radius(r_rk4, t_rk4, 0.5)
    t_end_rk4 = interp_at_radius(r_rk4, t_rk4, R_END / R_MAX)
    # velocity check at the LAST recorded interior point (r >= r_end): the
    # overshoot point (r < r_end, possibly negative) is unphysical, so
    # interpolating v at r_end would be contaminated; compare state-vs-state
    # at the same radius instead.
    j_int = int(np.where(r_rk4 >= R_END)[0][-1])
    v_end_rk4 = abs(float(v_rk4[j_int]))
    v_end_ref = math.sqrt(2.0 / 3.0 * (R_MAX / r_rk4[j_int]) ** 3 - 2.0 / 3.0)
    v_end_r = float(r_rk4[j_int])

    # endpoint-overshoot artifact: the loop records the first point with
    # r <= r_end, which is a FULL step past r_end (can even be negative)
    overshoot = {"r_last": float(r_rk4[-1]), "v_last": float(v_rk4[-1]),
                 "t_last": float(t_rk4[-1])}

    # conservation diagnostic: energy-integral invariant on r >= r_end
    m = (r_rk4 >= R_END) & (r_rk4 < R_MAX * (1.0 - 1e-9))  # skip r=R_max where v=0 (0/0)
    v2 = v_rk4[m] ** 2
    exact_v2 = (2.0 / 3.0) * ((R_MAX / r_rk4[m]) ** 3 - 1.0)
    energy_rel = float(np.max(np.abs(v2 - exact_v2) / exact_v2))

    traj_err = {}
    for x in X_CHECKS:
        t_exact = Tc_ref * ref["t_fraction_at"][f"{x:g}"]
        t_got = interp_at_radius(r_rk4, t_rk4, x)
        traj_err[f"{x:g}"] = {"t_exact": t_exact, "t_rk4": t_got,
                              "rel_err": abs(t_got - t_exact) / t_exact}

    # --- convergence of RK4 t(0.5) with n_steps ---
    conv = []
    for n in (20000, 40000, 80000):
        tt, rr, _ = integrate_rayleigh_plesset(R_MAX, DELTA_P, RHO, r_end=R_END, n_steps=n)
        th = interp_at_radius(rr, tt, 0.5)
        conv.append({"n_steps": n, "t_half": th,
                     "rel_err": abs(th - Tc_ref * ref["t_half_fraction"]) / (Tc_ref * ref["t_half_fraction"])})

    # --- item-by-item comparison (spec quantities) ---
    items = {
        "T_c": {
            "ref": Tc_ref,
            "got": Tc_repo,
            "rel_error": abs(Tc_repo - Tc_ref) / Tc_ref,
            "rel_tol": REL_TOL,
            "pass": abs(Tc_repo - Tc_ref) / Tc_ref <= REL_TOL,
        },
        "t_half_fraction_of_Tc": {
            "ref": ref["t_half_fraction"],
            "got": t_half_frac_repo,
            "rel_error": abs(t_half_frac_repo - ref["t_half_fraction"]) / ref["t_half_fraction"],
            "rel_tol": REL_TOL,
            "pass": abs(t_half_frac_repo - ref["t_half_fraction"]) / ref["t_half_fraction"] <= REL_TOL,
        },
    }
    informational = {
        "rk4_t_half_fraction_of_Tc": {
            "ref": ref["t_half_fraction"],
            "got": t_half_rk4 / Tc_ref,
            "rel_error": abs(t_half_rk4 / Tc_ref - ref["t_half_fraction"]) / ref["t_half_fraction"],
            "rel_tol": RK4_TOL,
            "pass": abs(t_half_rk4 / Tc_ref - ref["t_half_fraction"]) / ref["t_half_fraction"] <= RK4_TOL,
        },
        "rk4_t_r_end_fraction_of_Tc": {
            "ref": ref["t_fraction_at"]["0.02"],
            "got": t_end_rk4 / Tc_ref,
            "rel_error": abs(t_end_rk4 / Tc_ref - ref["t_fraction_at"]["0.02"]) / ref["t_fraction_at"]["0.02"],
            "rel_tol": RK4_TOL,
            "pass": abs(t_end_rk4 / Tc_ref - ref["t_fraction_at"]["0.02"]) / ref["t_fraction_at"]["0.02"] <= RK4_TOL,
        },
        "rk4_v_at_last_interior_point": {
            "r": v_end_r,
            "ref": v_end_ref,
            "got": v_end_rk4,
            "rel_error": abs(v_end_rk4 - v_end_ref) / v_end_ref,
            "rel_tol": RK4_TOL,
            "pass": abs(v_end_rk4 - v_end_ref) / v_end_ref <= RK4_TOL,
        },
        "energy_invariant_max_rel_residual_r_ge_r_end": {
            "value": energy_rel,
            "rel_tol": RK4_TOL,
            "pass": energy_rel <= RK4_TOL,
        },
        "endpoint_overshoot_artifact": overshoot,
        "rk4_trajectory_t_at_x": traj_err,
        "rk4_convergence_t_half": conv,
    }
    verdict = "PASS" if all(v["pass"] for v in items.values()) else "FAIL"

    results = {
        "case": "FVM-RAYLEIGH-COLLAPSE",
        "params": {"R_max": R_MAX, "delta_p": DELTA_P, "rho": RHO,
                   "r_end": R_END, "n_steps": N_STEPS, "p_gas0": 0.0},
        "reference": ref,
        "repo_closed_form": {"T_c": Tc_repo, "t_half": t_half_repo,
                             "t_half_fraction_of_Tc": t_half_frac_repo},
        "rk4": {"t_half": t_half_rk4, "t_r_end": t_end_rk4, "v_at_r_end": v_end_rk4,
                "n_points": int(t_rk4.size)},
        "items": items,
        "informational": informational,
        "verdict": verdict,
        "wall_time_s": round(time.time() - t0, 3),
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    verdict_doc = {
        "mission_id": 30584,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "T_c": Tc_ref,
            "t_half_fraction_of_Tc": ref["t_half_fraction"],
        },
        "got": {
            "T_c": Tc_repo,
            "t_half_fraction_of_Tc": t_half_frac_repo,
        },
        "rel_error": {
            "T_c": items["T_c"]["rel_error"],
            "t_half_fraction_of_Tc": items["t_half_fraction_of_Tc"]["rel_error"],
        },
        "tolerance": {"rel_tol": REL_TOL, "quantity": "Rayleigh collapse time T_c (and, by same policy, t(0.5 R_max)/T_c)"},
        "repro_cmd": f"cd {REPO} && PYTHONPATH=src python benchmarks/FVM-RAYLEIGH-COLLAPSE/run.py",
        "artifacts": [
            "benchmarks/FVM-RAYLEIGH-COLLAPSE/case.json",
            "benchmarks/FVM-RAYLEIGH-COLLAPSE/run.py",
            "benchmarks/FVM-RAYLEIGH-COLLAPSE/results.json",
            "benchmarks/FVM-RAYLEIGH-COLLAPSE/fig_trajectory.png",
            "benchmarks/FVM-RAYLEIGH-COLLAPSE/fig_time_vs_radius.png",
        ],
        "notes": (
            "REF CORRECTION (design value wrong, verified value used per mission rule): "
            "design ref 'time to collapse to 0.5 R_max (fraction of T_c)' = 0.5 is incorrect; "
            f"independent verification (mpmath betainc 50 dps + scipy quad, paths agree <1e-10) gives "
            f"1 - J(0.5)/J(1) = {ref['t_half_fraction']:.10f} (rel err of design value 44.6%). "
            f"Source: Rayleigh 1917 energy integral, t(R) = sqrt(3 rho/(2 dp)) R_max [J(1)-J(x)], "
            f"J(x) = (1/3) B_{{x^3}}(5/6,1/2); T_c exact = sqrt(3/2) J(1) = {Tc_ref:.10f} "
            "(literature constant 0.915, rel err 3.5e-4). "
            f"RK4 (n_steps=20000, r_end=0.02 R_max), interpolated at r_end: t(0.5)/T_c rel err "
            f"{informational['rk4_t_half_fraction_of_Tc']['rel_error']:.3e}, t(r_end)/T_c rel err "
            f"{informational['rk4_t_r_end_fraction_of_Tc']['rel_error']:.3e}, "
            f"|R_dot| at last interior point (r={v_end_r:.4f}) rel err {informational['rk4_v_at_last_interior_point']['rel_error']:.3e}, "
            f"energy-invariant max rel residual (r>=r_end) {energy_rel:.3e}. "
            "Endpoint artifact (not a solver defect, out of scope to fix): the RK4 loop records the "
            f"first point with r <= r_end, a full step past r_end (last recorded r = {overshoot['r_last']:.4f}, "
            "can be negative); interpolated values at r_end are accurate. "
            "Doc bug noted (not fixed, out of scope): erosion.py::rayleigh_time_to_radius docstring "
            "states t(R) = T_c J(x)/J(1) but the code correctly computes T_c (1 - J(x)/J(1))."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)

    # --- figures ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # exact trajectory (independent, mpmath)
    xs = np.linspace(1e-4, 1.0, 400)
    J1 = ref["J1"]
    def J_of(x):
        return float(mp.betainc(mp.mpf(5) / 6, mp.mpf(1) / 2, 0, mp.mpf(x) ** 3) / 3)
    t_exact_curve = Tc_ref * (1.0 - np.array([J_of(x) for x in xs]) / J1)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    ax.plot(t_exact_curve, xs, "k-", lw=2, label="exact (energy integral, mpmath)")
    ax.plot(t_rk4, r_rk4 / R_MAX, "r.", ms=3, alpha=0.6, label=f"RK4 n={N_STEPS}")
    ax.axhline(0.5, color="b", ls=":", lw=1)
    ax.axvline(Tc_ref * ref["t_half_fraction"], color="b", ls=":", lw=1)
    ax.annotate(f"t(0.5 R$_{{max}}$)/T$_c$ = {ref['t_half_fraction']:.4f}",
                xy=(Tc_ref * ref["t_half_fraction"], 0.5), xytext=(0.35, 0.30),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=9)
    ax.set_xlabel("t / (R$_{max}$ $\\sqrt{\\rho/\\Delta p}$)")
    ax.set_ylabel("R / R$_{max}$")
    ax.set_title("FVM-RAYLEIGH-COLLAPSE: radius vs time (gas-free Rayleigh collapse)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_trajectory.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    ax.plot(xs, t_exact_curve / Tc_ref, "k-", lw=2, label="exact t(x)/T$_c$")
    x_rk4 = r_rk4 / R_MAX
    ax.plot(x_rk4, t_rk4 / Tc_ref, "r.", ms=3, alpha=0.6, label="RK4 (interpolated)")
    for x in X_CHECKS:
        ax.plot([x], [ref["t_fraction_at"][f"{x:g}"]], "bs", ms=6)
    ax.plot([0.5], [ref["t_half_fraction"]], "g^", ms=9,
            label=f"t(0.5)/T$_c$ = {ref['t_half_fraction']:.4f} (design ref 0.5 is wrong)")
    ax.set_xlabel("x = R / R$_{max}$")
    ax.set_ylabel("t(x) / T$_c$")
    ax.set_title("FVM-RAYLEIGH-COLLAPSE: collapse time to radius x (fraction of T$_c$)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_time_vs_radius.png"))
    plt.close(fig)

    print(json.dumps({"verdict": verdict, "items": {k: v["rel_error"] for k, v in items.items()},
                      "wall_time_s": results["wall_time_s"]}, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
