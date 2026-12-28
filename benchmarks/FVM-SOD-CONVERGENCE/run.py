#!/usr/bin/env python3
"""FVM-SOD-CONVERGENCE benchmark driver (one-click reproduction).

Reuses the existing TensorFVM capability ``tensorfvm.verification.sod1978``
(run_case / star_plateaus / wave_positions / l1_errors / exact_star_state) --
no re-implementation of the solver or the measurement.

Grading
-------
* reference values: ``case.json`` ``ref`` (step-0 audited; see
  ``ref_correction`` for the design-value corrections and provenance).
* ``got``: measured on the grading grid (nx=400, order=2, HLLC, MC limiter,
  CFL 0.4, t_end=0.14) with the module's documented estimators:
  rarefaction head/tail from a line fit to the fan interior extrapolated to
  u=0 / u=u*; contact and shock from half-level rho crossings.
  Star states are the mean over the central 50 % of each plateau.
* PASS iff every one of the 8 quantities has rel_error <= rel_tol (0.02).
* L1 convergence order is reported for the whole ladder (orders 1 and 2);
  it is a reported quantity, not part of the 8-quantity PASS gate (the gate
  is ``wave_positions_and_star_state`` per the case spec).

Outputs: results.json, verdict.json, figures/ (profile + convergence pngs).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorfvm.verification import sod1978 as S  # noqa: E402


def _orders(rows):
    out = []
    for a, b in zip(rows[:-1], rows[1:]):
        if a["l1_rho"] > 0 and b["l1_rho"] > 0:
            out.append(math.log(a["l1_rho"] / b["l1_rho"]) / math.log(b["nx"] / a["nx"]))
    return out


def main() -> int:
    t_start = time.time()
    case = json.loads((BASE / "case.json").read_text())
    params = case["params"]
    ref = case["ref"]
    tol = case["tolerance"]["rel_tol"]
    grids = list(params["nx"])
    orders = [1, 2]
    g = case["grading_grid"]
    ref_nx, ref_order = g["nx"], g["order"]

    star = S.exact_star_state()
    cross = S.reference_cross_check()

    # ---- grid ladder (orders 1 and 2) -------------------------------------
    tables = {}
    for order in orders:
        rows = []
        for nx in grids:
            run = S.run_case(nx, order=order)
            plateau = S.star_plateaus(run["x"], run, star, run["t_end"])
            waves = S.wave_positions(run["x"], run, star, run["t_end"], plateau)
            l1 = S.l1_errors(run, star)
            rows.append({
                "order": order, "nx": nx, "dx": 1.0 / nx, "t_end": run["t_end"],
                "l1_rho": l1["l1_rho_point"], "l1_u": l1["l1_u_point"],
                "l1_p": l1["l1_p_point"], "l1_rho_cellavg": l1["l1_rho_cellavg"],
                "steps": run["steps"], "seconds": round(run["seconds"], 2),
                "positivity_fixes": run["positivity_fixes"],
                "drift_mass": run["budget_drift"]["mass"],
                "waves": {k: waves[k] for k in
                          ("rarefaction_head_x", "rarefaction_tail_x",
                           "contact_x", "shock_x")},
                "plateau": plateau,
            })
        tables[f"order{order}"] = rows

    # ---- grading-grid measurement -----------------------------------------
    ref_row = next(r for r in tables[f"order{ref_order}"] if r["nx"] == ref_nx)
    got = {
        "shock_position": ref_row["waves"]["shock_x"],
        "contact_position": ref_row["waves"]["contact_x"],
        "rarefaction_head": ref_row["waves"]["rarefaction_head_x"],
        "rarefaction_tail": ref_row["waves"]["rarefaction_tail_x"],
        "p_star": ref_row["plateau"]["p_star"],
        "u_star": ref_row["plateau"]["u_star"],
        "rho_star_left": ref_row["plateau"]["rho_star_left"],
        "rho_star_right": ref_row["plateau"]["rho_star_right"],
    }
    rel_error = {k: abs(got[k] - ref[k]) / abs(ref[k]) for k in ref}
    per_qty_pass = {k: bool(rel_error[k] <= tol) for k in ref}
    verdict = "PASS" if all(per_qty_pass.values()) else "FAIL"

    l1_orders = {f"order{o}": _orders(tables[f"order{o}"]) for o in orders}
    max_drift = max(abs(r["drift_mass"]) for rows in tables.values() for r in rows)
    max_fixes = max(r["positivity_fixes"] for rows in tables.values() for r in rows)

    # ---- figures ------------------------------------------------------------
    figdir = BASE / "figures"
    figdir.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    # 1: profiles vs exact at t=0.14 (finest grid, order 2)
    run = S.run_case(max(grids), order=ref_order)
    exact = S.exact_sample((run["x"] - S.X0) / run["t_end"], star)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.4))
    for ax, (key, label) in zip(axes, (("rho", r"$\rho$"), ("u", r"$u$"), ("p", r"$p$"))):
        ax.plot(run["x"], run[key], "-", lw=1.1,
                label=f"TensorFVM order {ref_order} (nx={max(grids)})")
        ax.plot(run["x"], exact[key], "--", lw=1.0, color="crimson",
                label="exact Riemann (independent)")
        ax.set_xlabel("x"); ax.set_ylabel(label)
        ax.set_title(f"{label} at t = {run['t_end']:g}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Sod (1978) shock tube, TensorFVM HLLC vs exact solution at t = 0.14",
                 fontsize=11)
    fig.tight_layout()
    f1 = figdir / "sod_profiles_t0.14.png"
    fig.savefig(f1, dpi=140); plt.close(fig)
    figs.append(str(f1))

    # 2: L1 convergence
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for order in orders:
        rows = tables[f"order{order}"]
        h = [1.0 / r["nx"] for r in rows]
        ax.loglog(h, [r["l1_rho"] for r in rows], "o-",
                  label=f"Sod, order {order} (observed "
                        f"{', '.join(f'{v:.2f}' for v in l1_orders[f'order{order}'])})")
    hh = np.array([1.0 / r["nx"] for r in tables[f"order{orders[0]}"]])
    ax.loglog(hh, 3e-3 * (hh / hh[0]) ** 1.0, "k:", lw=1.0, label="slope 1 reference")
    ax.set_xlabel("h = 1/nx"); ax.set_ylabel(r"$L_1$ error in $\rho$ (point)")
    ax.set_title("Sod solution: L1 vs h (discontinuous, TVD-limited)")
    ax.legend(fontsize=7); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    f2 = figdir / "sod_l1_convergence.png"
    fig.savefig(f2, dpi=140); plt.close(fig)
    figs.append(str(f2))

    # 3: criterion margins
    labels = list(ref.keys())
    errs = [rel_error[k] * 100.0 for k in labels]
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.bar(range(len(labels)), errs,
           color=["#3b6ea5" if per_qty_pass[k] else "#c0392b" for k in labels])
    ax.scatter(range(len(labels)), [tol * 100.0] * len(labels), marker="_",
               s=400, color="crimson", label=f"acceptance threshold ({tol*100:.0f} %)")
    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("relative error vs exact [%]")
    ax.set_title(f"Sod criteria at t = 0.14, order {ref_order}, nx = {ref_nx}", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    f3 = figdir / "sod_criteria_margins.png"
    fig.savefig(f3, dpi=140); plt.close(fig)
    figs.append(str(f3))

    # ---- results + verdict ---------------------------------------------------
    results = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "case": "FVM-SOD-CONVERGENCE",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "setup": {
            "geometry": "1-D, x in [0,1], diaphragm at x0 = 0.5, ny = 1",
            "initial_state": {"left": S.LEFT, "right": S.RIGHT, "gamma": S.GAMMA},
            "t_end": params["t_end"], "flux": params["flux_mode"],
            "reconstruction": "MUSCL-Hancock + MC limiter (order 2), donor cell (order 1)",
            "cfl": params["cfl"], "boundaries": params["boundaries"],
            "grids": grids, "orders": orders,
            "grading_grid": {"nx": ref_nx, "order": ref_order},
        },
        "reference": {
            "published_values": S.PUBLISHED,
            "source": S.PUBLISHED_SOURCE,
            "independent_exact_star_state": star,
            "cross_check": cross,
            "position_rule": "x_ref = x0 + S t with S from the exact wave speeds",
            "ref_correction": case["ref_correction"],
        },
        "tables": tables,
        "l1_orders_sod": l1_orders,
        "got": got,
        "rel_error": rel_error,
        "per_quantity_pass": per_qty_pass,
        "conservation": {"max_abs_mass_drift": max_drift,
                         "max_positivity_fixes": max_fixes},
        "wall_seconds": round(time.time() - t_start, 1),
        "figures": figs,
    }
    (BASE / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "repro_cmd": f"cd {BASE} && python3 run.py",
        "artifacts": ["results.json", "verdict.json"] + [f"figures/{Path(f).name}" for f in figs],
        "notes": (
            "Step-0 reference audit: design ref shock_position 0.77563 -> 0.745302 and "
            "rarefaction_head 0.29418 -> 0.334350 (x0 + S*t, t=0.14, exact wave speeds "
            "1.75216 / -1.18322, Sod 1978; Toro 2009 Ch.4); contact 0.62973 -> 0.629843, "
            "tail 0.49296 -> 0.490162 (minor); star states unchanged (correct in design). "
            "Corrected values from an independent NumPy bisection (Toro 4.6/4.7) that "
            "reproduces the published star state to 5 decimals. Grading grid nx=400 "
            "order=2 (HLLC, MC, CFL 0.4). L1 observed orders (Sod, point): "
            + ", ".join(f"order{o}: {', '.join(f'{v:.3f}' for v in l1_orders[f'order{o}'])}"
                        for o in orders)
            + ". PASS gate = all 8 quantities within rel_tol=0.02."
        ),
    }
    (BASE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(json.dumps({"verdict": verdict, "rel_error_pct":
                      {k: round(v * 100, 3) for k, v in rel_error.items()},
                      "l1_orders_sod": l1_orders,
                      "wall_seconds": verdict_doc and results["wall_seconds"]}, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
