#!/usr/bin/env python3
"""FVM-TAYLOR-GREEN-2D: one-click reproducible benchmark runner.

Benchmark case ``BENCH-FVM-TAYLOR-GREEN-2D`` (mission 31517, case landing
mission 31528) on TensorFVM.

The periodic MAC prototype (:mod:`tensorfvm.periodic_mac`) is advanced against
the *exact* single-mode Taylor--Green vortex on a doubly periodic box
``[0, 2pi]^2`` (extended uniformly in z with ``nz = 4``).  The reference is the
exact unforced incompressible nonlinear Navier--Stokes solution::

    u = A cos(x) sin(y) exp(-2 nu t)
    v = -A sin(x) cos(y) exp(-2 nu t)
    w = 0
    p = -(A^2/4)(cos 2x + cos 2y) exp(-4 nu t)          (rho = 1)
    E(t) = rho Lz A^2 pi^2 exp(-4 nu t)

Nothing is fitted: the decay rate is set by viscosity alone and the pressure
field is fixed by the nonlinear advection balance.  The discrete face samples
are exactly divergence free when ``dx == dy`` (no projection needed at t=0).

Gates (rel_tol = 0.02, declared in ``spec.json`` / ``case.json``):
  * kinetic-energy ratio ``E(1)/E(0)`` vs ``exp(-4 nu t) = 0.818731``
  * logarithmic decay rate ``-d ln E/dt`` vs ``4 nu = 0.2``
  * (reported, not gated) velocity L2 error vs the exact field

Outputs (all written into ``--output``):
  * ``metrics.json``  -- raw measurements, zero-hand-copy source of truth
  * ``result.json``   -- TensorBench ``benchmark-result.schema.json`` record
  * two PNG figures (field map, energy-decay curve)

Usage (in the worktree):
    PYTHONPATH=src python benchmarks/FVM-TAYLOR-GREEN-2D/run.py [--output DIR]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import torch

from tensorfvm.periodic_mac import PeriodicMACSolver, PeriodicMACConfig
from tensorfvm.verification.taylor_green_mac import (
    TaylorGreenCase,
    compare,
    exact_fields,
    initialise,
    run_to,
)

BOX = 2 * math.pi
CASE = TaylorGreenCase(amplitude=1.0, viscosity=0.05, density=1.0)
T_END = 1.0
DT = 0.01
LADDER = (32, 64, 128)
NZ = 4  # number of uniform layers in z (the solution is z-invariant)
# Case-spec reference (6-dp rounding of the exact value; the official gate).
CASE_REF_ENERGY_RATIO = 0.818731
CASE_REF_DECAY_RATE = 0.2

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPEC_PATH = HERE / "spec.json"


def load_spec(path: Path = SPEC_PATH) -> dict:
    """Load the TensorBench contract that drives the acceptance gate."""
    return json.loads(path.read_text())


def build(nx: int, ny: int | None = None, nz: int = NZ, dt: float = DT,
          viscosity: float = 0.05) -> PeriodicMACSolver:
    """Construct the periodic MAC solver on the [0,2pi]^2 (x nz) box."""
    return PeriodicMACSolver(PeriodicMACConfig(
        nx=nx, ny=ny or nx, nz=nz, lengths_m=(BOX, BOX, BOX),
        density_kg_m3=1.0, viscosity_pa_s=viscosity, time_step_s=dt,
        nonlinear_tolerance=1e-12, nonlinear_iterations=100))


def run_grid(n: int, dt: float = DT, t_end: float = T_END,
             case: TaylorGreenCase = CASE, capture: bool = False) -> dict:
    """Run one grid of the ladder to ``t_end`` and return the full comparison.

    With ``capture=True`` the energy-decay curve and the final x-face velocity
    field are returned as well, so the figures can be produced from this very
    run instead of solving the same case again.
    """
    solver = build(n, dt=dt, viscosity=case.viscosity)
    init = initialise(solver, case)
    t0 = time.time()
    steps = run_to(solver, t_end)
    wall_s = time.time() - t0
    result = compare(solver, case, init["kinetic_energy_J"])
    result["wall_time_s"] = wall_s
    result["steps"] = steps
    result["initial"] = init
    if capture:
        e0 = init["kinetic_energy_J"]
        result["energy_curve"] = ([{"t": 0.0, "ratio": 1.0}] +
                                  [{"t": rec["time_s"],
                                    "ratio": rec["kinetic_after_J"] / e0}
                                   for rec in solver.history])
        exact = exact_fields(solver, case, solver.time)
        result["field_u_numeric"] = solver.velocity[0, 0].detach().cpu().numpy()
        result["field_u_exact"] = exact["velocity"][0, 0].detach().cpu().numpy()
        result["field_spacing"] = (solver.spacing[0], solver.spacing[1])
    return result


def energy_curve(n: int, dt: float = DT, t_end: float = T_END) -> list[dict]:
    """Record E(t)/E(0) at every step for the decay-curve figure."""
    solver = build(n, dt=dt)
    init = initialise(solver, CASE)
    e0 = init["kinetic_energy_J"]
    curve = [{"t": 0.0, "ratio": 1.0}]
    run_to(solver, t_end)
    for rec in solver.history:
        curve.append({"t": rec["time_s"], "ratio": rec["kinetic_after_J"] / e0})
    return curve


DT_SWEEP = (0.02, 0.01, 0.005)
NU_SWEEP = (0.025, 0.05, 0.1)
SENSITIVITY_GRID = 32  # the sweeps answer trend questions; the coarse grid keeps
#                        the whole case inside a two-minute single-core budget


def sensitivity_study(primary_n: int, t_end: float, dt: float,
                       grid: int = SENSITIVITY_GRID) -> dict:
    """Informational sensitivity studies around the primary configuration.

    Two questions are asked, neither of them part of the acceptance gate:

    * *temporal* -- does the measured decay depend on the time step?  The
      exact solution is time-independent, so halving ``dt`` must leave the
      energy ratio and the decay rate unchanged to solver accuracy.
    * *physical* -- is the decay set by viscosity alone?  The exact rate is
      ``4 nu``, so the measured rate must follow ``nu`` linearly.

    Both sweeps compare against the *exact* value for their own parameters
    (not against the case reference, which is only defined for nu = 0.05).
    """
    out: dict = {
        "note": ("informational only: these sweeps are NOT part of the acceptance "
                 "gate; each row is compared with the exact solution for its own "
                 "(dt, nu). They are run on the coarse grid because they answer "
                 "trend questions (does the answer depend on dt? does the decay "
                 "follow nu?), not accuracy questions; the acceptance-gated "
                 "measurement stays on the primary grid."),
        "grid": grid,
        "dt_sweep": [],
        "nu_sweep": [],
    }
    for d in DT_SWEEP:
        r = run_grid(grid, dt=d, t_end=t_end, case=CASE)
        e = r["energy"]
        out["dt_sweep"].append({
            "n": grid,
            "dt_s": d,
            "steps": r["steps"],
            "wall_time_s": r["wall_time_s"],
            "energy_ratio": e["energy_ratio"],
            "exact_energy_ratio": e["exact_energy_ratio"],
            "energy_ratio_relative_error": e["relative_error"],
            "decay_rate_1_s": e["measured_decay_rate_1_s"],
            "decay_rate_relative_error": e["decay_rate_relative_error"],
            "velocity_relative_l2": r["velocity_relative_l2"],
        })
    for nu in NU_SWEEP:
        case = TaylorGreenCase(amplitude=CASE.amplitude, viscosity=nu,
                                density=CASE.density)
        r = run_grid(grid, dt=dt, t_end=t_end, case=case)
        e = r["energy"]
        out["nu_sweep"].append({
            "n": grid,
            "dt_s": dt,
            "nu": nu,
            "steps": r["steps"],
            "wall_time_s": r["wall_time_s"],
            "energy_ratio": e["energy_ratio"],
            "exact_energy_ratio": e["exact_energy_ratio"],
            "energy_ratio_relative_error": e["relative_error"],
            "decay_rate_1_s": e["measured_decay_rate_1_s"],
            "exact_decay_rate_1_s": e["exact_decay_rate_1_s"],
            "decay_rate_relative_error": e["decay_rate_relative_error"],
            "velocity_relative_l2": r["velocity_relative_l2"],
        })
    return out


# --------------------------------------------------------------------------- #
# TensorBench result record
# --------------------------------------------------------------------------- #
def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _git_info(root: Path, output_dir: Path) -> tuple[str, bool]:
    """Return (revision, source-dirty).

    ``dirty`` reports whether *source* files (tracked files outside the output
    directory of this run) differ from HEAD.  The artifacts this run rewrites
    (metrics.json, result.json, the PNGs) are excluded, otherwise every run
    would report a dirty tree; untracked files are ignored for the same reason.
    """
    try:
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        names = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "HEAD", "--"],
                               capture_output=True, text=True, check=True).stdout.split()
        try:
            out_rel = str(output_dir.resolve().relative_to(root.resolve()))
        except ValueError:
            out_rel = None
        source_changes = [n for n in names
                          if out_rel is None or not n.replace("\\", "/").startswith(out_rel + "/")]
        return rev, bool(source_changes)
    except Exception:
        return "unknown", True


VOLATILE_KEYS = ("wall_time_s",)
# The acceptance-bearing parts of the artifact.  Informational blocks (e.g. the
# sensitivity sweeps) may legitimately change when the runner itself changes,
# so they are not part of the reproducibility comparison.
REPRODUCIBILITY_KEYS = ("case", "ladder", "primary", "energy_curve")


def _strip_volatile(obj):
    """Drop timing-only fields so two runs can be compared bit-exactly."""
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def reproducibility_against(previous: dict | None, current: dict) -> tuple[str, str]:
    """Compare this run with a previously stored ``metrics.json``.

    ``passed``  -- the re-run reproduces the stored artifact exactly (timings
                   excluded); this is a machine check, not a claim.
    ``failed``  -- the stored artifact differs, i.e. the run is not reproducible.
    ``not_checked`` -- no previous artifact was present to compare against.
    """
    if previous is None:
        return "not_checked", ("no previously stored metrics.json was present in the "
                               "output directory, so no bit-exactness comparison was made")
    differences = []
    for key in REPRODUCIBILITY_KEYS:
        if key not in previous:
            differences.append(f"{key} absent from the stored artifact")
        elif _strip_volatile(previous[key]) != _strip_volatile(current[key]):
            differences.append(f"{key} differs")
    if not differences:
        return "passed", ("the re-run reproduces the stored metrics.json bit-exactly "
                          "for the acceptance-bearing blocks %s (wall-clock timings "
                          "excluded)" % (list(REPRODUCIBILITY_KEYS),))
    return "failed", ("the re-run DIFFERS from the stored metrics.json in the "
                      "acceptance-bearing blocks: %s" % "; ".join(differences))


def _compare(value: float, comparator: str, threshold: float) -> bool:
    if comparator == "<=":
        return value <= threshold
    if comparator == "<":
        return value < threshold
    if comparator == ">=":
        return value >= threshold
    if comparator == ">":
        return value > threshold
    raise ValueError(f"unsupported comparator {comparator!r}")


def evaluate_criteria(spec: dict, values: dict[str, float]) -> list[dict]:
    """Evaluate the declared acceptance criteria against measured values."""
    out = []
    for crit in spec["acceptance"]["criteria"]:
        metric = crit["metric"]
        value = values.get(metric)
        threshold = crit["threshold"]
        comparator = crit["comparator"]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            state, passed = "not_measured", None
        else:
            passed = bool(_compare(float(value), comparator, float(threshold)))
            state = "passed" if passed else "failed"
        entry = {
            "criterion_id": crit["criterion_id"],
            "metric": metric,
            "comparator": comparator,
            "threshold": threshold,
            "state": state,
        }
        if "unit" in crit:
            entry["unit"] = crit["unit"]
        if "rationale" in crit:
            entry["rationale"] = crit["rationale"]
        entry["value"] = None if value is None else float(value)
        entry["passed"] = passed
        out.append(entry)
    return out


def build_result(spec: dict, metrics: dict, out_dir: Path, started_at: str,
                 ended_at: str, duration_s: float, run_id: str,
                 artifacts: list[dict], exit_code: int,
                 reproducibility: tuple[str, str]) -> dict:
    """Assemble the TensorBench ``benchmark-result.schema.json`` record."""
    primary = metrics["primary"]
    values: dict[str, float] = {
        "kinetic_energy_ratio_E1_E0": primary["energy_ratio"],
        "logarithmic_energy_decay_rate_1_s": primary["decay_rate_1_s"],
        "kinetic_energy_ratio_relative_error": primary["energy_ratio_relative_error_vs_case_ref"],
        "logarithmic_energy_decay_rate_relative_error": primary["decay_rate_relative_error_vs_case_ref"],
        "velocity_relative_l2": primary["velocity_relative_l2"],
        "pressure_relative_l2": primary["pressure_relative_l2"],
        "max_divergence_1_s": primary["max_divergence_s_inv"],
    }
    criteria = evaluate_criteria(spec, values)
    criteria_total = len(criteria)
    criteria_passed = sum(1 for c in criteria if c["state"] == "passed")
    acceptance_status = "passed" if criteria_passed == criteria_total else "failed"

    metric_records = []
    for m in spec["metrics"]:
        value = values.get(m["name"])
        if value is None:
            continue
        rec = {"name": m["name"], "value": float(value), "unit": m["unit"],
               "kind": m["kind"]}
        if "aggregation" in m:
            rec["aggregation"] = m["aggregation"]
        if "better" in m:
            rec["better"] = m["better"]
        if "description" in m:
            rec["method"] = m["description"]
        metric_records.append(rec)

    revision, dirty = _git_info(REPO_ROOT, out_dir)
    spec_bytes = SPEC_PATH.read_bytes()
    configuration = dict(spec["workload"]["configuration"])
    configuration["measured_grid_primary"] = primary["n"]
    configuration["measured_dt_s"] = metrics["case"]["dt"]
    configuration["measured_t_end_s"] = metrics["case"]["t_end"]
    if "sensitivity" in metrics:
        configuration["sensitivity_grid"] = metrics["sensitivity"]["grid"]

    return {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "benchmark": {
            "benchmark_id": spec["benchmark"]["benchmark_id"],
            "version": spec["benchmark"]["version"],
        },
        "implementation": {
            "project": "TensorFVM",
            "revision": revision,
            "dirty": bool(dirty),
            "version": "1.0.0",
        },
        "workload": {
            "workload_id": spec["workload"]["workload_id"],
            "version": spec["workload"]["version"],
            "configuration": configuration,
            "repetitions": int(spec["protocol"]["repetitions"]),
        },
        "environment": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_cores": os.cpu_count() or 1,
            "precision": "float64",
            "parallelism": {"torch_num_threads": torch.get_num_threads()},
            "dependencies": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": __import__("numpy").__version__,
            },
            "runtime": {
                "device": "cpu",
                "wall_time_primary_s": primary.get("wall_time_s"),
            },
        },
        "execution": {
            "status": "success",
            "started_at": started_at,
            "ended_at": ended_at,
            "duration_seconds": round(duration_s, 3),
            "exit_code": exit_code,
            "command": " ".join(spec["workload"]["command"]),
            "timeout_seconds": spec["execution"]["timeout_seconds"],
            "notes": ("run.py executed the grid ladder %s and wrote metrics.json + "
                      "result.json + two PNG figures into %s; the acceptance gate is "
                      "evaluated from spec.json against the measured values. "
                      "execution.status = success means the workload ran to "
                      "completion; the benchmark verdict is acceptance.status, and "
                      "exit_code = 1 signals a failed acceptance gate (the run.py "
                      "convention for a benchmark that must fail loudly)."
                      % ([r["n"] for r in metrics["ladder"]], out_dir)),
        },
        "metrics": metric_records,
        "artifacts": artifacts,
        "validation": {
            "schema": "not_checked",
            "execution": "passed",
            "correctness": "passed" if acceptance_status == "passed" else "failed",
            "reproducibility": reproducibility[0],
            "comparability": "not_applicable",
            "details": (
                "correctness: the primary %dx%dx%d run is compared against the exact "
                "Taylor-Green solution (Taylor & Green 1937); all declared acceptance "
                "criteria are evaluated in the acceptance block. comparability: not "
                "applicable - single-implementation case with an exact analytic "
                "reference, no peer implementation is compared. reproducibility: %s"
                % (primary["n"], primary["n"], metrics["case"]["nz"], reproducibility[1])),
        },
        "acceptance": {
            "status": acceptance_status,
            "criteria": criteria,
            "criteria_total": criteria_total,
            "criteria_passed": criteria_passed,
            "reference": spec["acceptance"]["reference"],
            "method": ("case.json / spec.json tolerance rel_tol = 0.02 applied to the "
                       "kinetic-energy ratio against the case reference 0.818731 "
                       "(= exp(-4 nu t) rounded to 6 dp) and to the logarithmic decay "
                       "rate against 4 nu = 0.2 1/s."),
        },
        "score": {
            "kind": "criteria_pass_ratio",
            "value": (criteria_passed / criteria_total) if criteria_total else None,
            "status": acceptance_status,
            "criteria_total": criteria_total,
            "criteria_passed": criteria_passed,
            "primary_metric": {
                "name": spec["workload"]["primary_metric"],
                "value": values["kinetic_energy_ratio_E1_E0"],
                "unit": "dimensionless",
                "better": "target",
            },
            "method": "fraction of declared acceptance criteria whose measured value satisfies the declared comparator",
        },
        "provenance": {
            "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
            "configuration_sha256": _sha256_json(configuration),
            "criteria_sha256": _sha256_json(spec["acceptance"]["criteria"]),
            "repetitions": [{
                "run_id": run_id,
                "started_at": started_at,
                "ended_at": ended_at,
                "grid_ladder": [r["n"] for r in metrics["ladder"]],
            }],
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="output directory (default: this benchmark directory)")
    parser.add_argument("--ladder", type=int, nargs="+", default=list(LADDER),
                        help="grid ladder to run (default: 32 64 128)")
    parser.add_argument("--t-end", type=float, default=T_END)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--sensitivity-grid", type=int, default=SENSITIVITY_GRID,
                        help="grid used for the informational dt / nu sweeps "
                             f"(default: {SENSITIVITY_GRID})")
    parser.add_argument("--no-sensitivity", dest="sensitivity", action="store_false",
                        help="skip the informational dt / nu sensitivity sweeps")
    parser.add_argument("--allow-fail", action="store_true",
                        help="exit 0 even when the acceptance gate fails "
                             "(the gate verdict is in result.json:acceptance.status)")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    spec = load_spec()
    previous_metrics = None
    previous_path = out / "metrics.json"
    if previous_path.exists():
        try:
            previous_metrics = json.loads(previous_path.read_text())
        except Exception:
            previous_metrics = None
    started_at = _utc_now()
    t_start = time.time()

    ladder = []
    for n in args.ladder:
        print(f"running grid {n}x{n} ...", flush=True)
        ladder.append(run_grid(n, dt=args.dt, t_end=args.t_end, capture=(n == 64)))
        print(f"  n={n} velocity_l2={ladder[-1]['velocity_relative_l2']:.6g} "
              f"energy_ratio_err={ladder[-1]['energy']['relative_error']:.6g} "
              f"wall={ladder[-1]['wall_time_s']:.1f}s", flush=True)

    # Primary gate: the 64x64 row (or the finest row if 64 is not in the ladder).
    primary = next((r for r in ladder if r["grid"]["nx"] == 64), ladder[-1])
    energy = primary["energy"]

    def case_ref_rel_error(measured: float, case_ref: float) -> float:
        """Relative error against the *case-spec* reference (the official gate)."""
        return abs(measured - case_ref) / case_ref

    metrics = {
        "schema": "tensorfvm.benchmark-FVM-TAYLOR-GREEN-2D/1",
        "case": {
            "code": "FVM-TAYLOR-GREEN-2D",
            "A": CASE.amplitude,
            "nu": CASE.viscosity,
            "rho": CASE.density,
            "box": [BOX, BOX, BOX],
            "nz": NZ,
            "t_end": args.t_end,
            "dt": args.dt,
            "exact_energy_ratio": math.exp(-CASE.energy_decay_exponent * args.t_end),
            "exact_decay_rate_1_s": CASE.energy_decay_exponent,
            "case_ref_energy_ratio": CASE_REF_ENERGY_RATIO,
            "case_ref_decay_rate_1_s": CASE_REF_DECAY_RATE,
        },
        "ladder": [
            {
                "n": r["grid"]["nx"],
                "dx_m": r["dx_m"],
                "steps": r["steps"],
                "wall_time_s": r["wall_time_s"],
                "velocity_relative_l2": r["velocity_relative_l2"],
                "pressure_relative_l2": r["pressure_relative_l2"],
                "energy_ratio": r["energy"]["energy_ratio"],
                "energy_ratio_relative_error": r["energy"]["relative_error"],
                "energy_ratio_relative_error_vs_case_ref": case_ref_rel_error(
                    r["energy"]["energy_ratio"], CASE_REF_ENERGY_RATIO),
                "decay_rate_1_s": r["energy"]["measured_decay_rate_1_s"],
                "decay_rate_relative_error": r["energy"]["decay_rate_relative_error"],
                "decay_rate_relative_error_vs_case_ref": case_ref_rel_error(
                    r["energy"]["measured_decay_rate_1_s"], CASE_REF_DECAY_RATE),
                "max_divergence_s_inv": r["max_divergence_s_inv"],
            }
            for r in ladder
        ],
        "primary": {
            "n": primary["grid"]["nx"],
            "velocity_relative_l2": primary["velocity_relative_l2"],
            "pressure_relative_l2": primary["pressure_relative_l2"],
            "energy_ratio": energy["energy_ratio"],
            "energy_ratio_relative_error": energy["relative_error"],
            "energy_ratio_relative_error_vs_case_ref": case_ref_rel_error(
                energy["energy_ratio"], CASE_REF_ENERGY_RATIO),
            "decay_rate_1_s": energy["measured_decay_rate_1_s"],
            "decay_rate_relative_error": energy["decay_rate_relative_error"],
            "decay_rate_relative_error_vs_case_ref": case_ref_rel_error(
                energy["measured_decay_rate_1_s"], CASE_REF_DECAY_RATE),
            "max_divergence_s_inv": primary["max_divergence_s_inv"],
            "velocity_z_max_abs_m_s": primary["velocity_z_max_abs_m_s"],
        },
        "energy_curve": (primary.get("energy_curve")
                          or energy_curve(primary["grid"]["nx"], dt=args.dt,
                                          t_end=args.t_end)),
    }

    sensitivity = None
    if args.sensitivity:
        print("sensitivity studies (dt sweep, nu sweep) ...", flush=True)
        sensitivity = sensitivity_study(primary["grid"]["nx"], args.t_end, args.dt,
                                        grid=args.sensitivity_grid)
        metrics["sensitivity"] = sensitivity
        for row in sensitivity["dt_sweep"]:
            print(f"  dt={row['dt_s']} energy_ratio={row['energy_ratio']:.8f} "
                  f"err={row['energy_ratio_relative_error']:.3g}", flush=True)
        for row in sensitivity["nu_sweep"]:
            print(f"  nu={row['nu']} rate={row['decay_rate_1_s']:.8f} "
                  f"exact={row['exact_decay_rate_1_s']:.8f} "
                  f"err={row['decay_rate_relative_error']:.3g}", flush=True)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- figures --------------------------------------------------------- #
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        # 1. field plot: u-velocity (x-face) at t=t_end on the primary grid,
        #    taken from the primary ladder run (no second solve).
        if "field_u_numeric" in primary:
            u_num = primary["field_u_numeric"]   # (ny, nx) z=0 slice
            u_ex = primary["field_u_exact"]
            dx, dy = primary["field_spacing"]
        else:
            solver = build(primary["grid"]["nx"], dt=args.dt)
            initialise(solver, CASE)
            run_to(solver, args.t_end)
            exact = exact_fields(solver, CASE, solver.time)
            u_num = solver.velocity[0, 0].detach().cpu().numpy()
            u_ex = exact["velocity"][0, 0].detach().cpu().numpy()
            dx, dy = solver.spacing[0], solver.spacing[1]
        x = (np.arange(u_num.shape[1]) + 1.0) * dx
        y = (np.arange(u_num.shape[0]) + 0.5) * dy
        X, Y = np.meshgrid(x, y)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        vmax = max(abs(u_num).max(), abs(u_ex).max())
        for ax, field, title in ((axes[0], u_num, "numeric u (x-face)"),
                                 (axes[1], u_ex, "exact u")):
            im = ax.pcolormesh(X, Y, field, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(title)
            ax.set_xlabel("x"); ax.set_ylabel("y")
            ax.set_aspect("equal")
            fig.colorbar(im, ax=ax, shrink=0.85)
        fig.suptitle(f"Taylor-Green vortex, t={args.t_end}s, n={primary['grid']['nx']}, "
                     f"nu={CASE.viscosity}")
        fig.tight_layout()
        fig.savefig(out / "tgv-field.png", dpi=150)
        plt.close(fig)

        # 2. energy-decay curve vs exact exp(-4 nu t)
        curve = metrics["energy_curve"]
        t = np.array([c["t"] for c in curve])
        ratio = np.array([c["ratio"] for c in curve])
        texact = np.linspace(0, args.t_end, 200)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(t, ratio, "o-", ms=3, label="solver E(t)/E(0)")
        ax.plot(texact, np.exp(-CASE.energy_decay_exponent * texact),
                "--", label="exact exp(-4 nu t)")
        ax.set_xlabel("t (s)"); ax.set_ylabel("E(t)/E(0)")
        ax.set_title(f"Kinetic-energy decay, n={primary['grid']['nx']}, "
                     f"rate={energy['measured_decay_rate_1_s']:.4f} vs 0.2")
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "tgv-energy-decay.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # figures are auxiliary; never fail the run
        metrics["figure_error"] = f"{type(exc).__name__}: {exc}"
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- TensorBench result record --------------------------------------- #
    ended_at = _utc_now()
    duration_s = time.time() - t_start
    run_id = "fvm-taylor-green-2d-%s-%s" % (
        started_at.replace("-", "").replace(":", "").replace("T", "T").replace("Z", "Z"),
        hashlib.sha256(f"{started_at}{duration_s}".encode()).hexdigest()[:8])
    artifacts = []
    for name in ("metrics.json", "tgv-field.png", "tgv-energy-decay.png"):
        path = out / name
        if path.exists():
            media = "image/png" if name.endswith(".png") else "application/json"
            artifacts.append({
                "name": name,
                "uri": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT)
                else str(path),
                "media_type": media,
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            })
    acceptance_ok = all(c["state"] == "passed" for c in
                        evaluate_criteria(spec, {
                            "kinetic_energy_ratio_E1_E0": metrics["primary"]["energy_ratio"],
                            "logarithmic_energy_decay_rate_1_s": metrics["primary"]["decay_rate_1_s"],
                            "kinetic_energy_ratio_relative_error": metrics["primary"]["energy_ratio_relative_error_vs_case_ref"],
                            "logarithmic_energy_decay_rate_relative_error": metrics["primary"]["decay_rate_relative_error_vs_case_ref"],
                            "velocity_relative_l2": metrics["primary"]["velocity_relative_l2"],
                            "pressure_relative_l2": metrics["primary"]["pressure_relative_l2"],
                            "max_divergence_1_s": metrics["primary"]["max_divergence_s_inv"],
                        }))
    exit_code = 0 if (acceptance_ok or args.allow_fail) else 1
    repro_state, repro_detail = reproducibility_against(previous_metrics, metrics)
    result = build_result(spec, metrics, out, started_at, ended_at, duration_s,
                           run_id, artifacts, exit_code,
                           (repro_state, repro_detail))
    (out / "result.json").write_text(json.dumps(result, indent=2))

    # If the TensorBench schema is available locally, validate the record.
    schema_path = Path("/root/tensor-ecosystem/TensorBench/schemas/benchmark-result.schema.json")
    if schema_path.exists():
        try:
            import jsonschema
            jsonschema.validate(result, json.loads(schema_path.read_text()))
            result["validation"]["schema"] = "passed"
            print("result.json validates against benchmark-result.schema.json")
        except Exception as exc:
            result["validation"]["schema"] = "failed"
            result["validation"]["details"] += " schema validation failed: %s" % exc
            print("SCHEMA VALIDATION FAILED:", exc)
        (out / "result.json").write_text(json.dumps(result, indent=2))

    print("metrics written:", out / "metrics.json")
    print("result written:", out / "result.json")
    print("acceptance:", result["acceptance"]["status"],
          "(%d/%d criteria passed)" % (result["acceptance"]["criteria_passed"],
                                        result["acceptance"]["criteria_total"]))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
