"""Integrate a resting exact gas disc using mixed-cell-weighted CSF and measure pressure and motion."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_resting_disc import observe_disc
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def run(cells, method, offset, tension):
    solver = make_hysing_solver(2, cells, "plic", exact_disc=True, material_momentum=True,
                                conservative_stress=True, harmonic_vertex=True, curvature=method,
                                mixed_cell_weighting=True)
    solver.tp.gravity = 0.
    solver.props.surface_tension = tension
    return observe_disc(solver, 40, offset, dt=.000125, record_instantaneous=True)


def measure(*, extend=False):
    arc_method = "height_circular_extended" if extend else "height_circular"
    rows = []
    for n in (8, 16, 32):
        for offset in ((0., 0.), (.25, .375)):
            for method in ("height_parabola", arc_method):
                history = run(n, method, offset, True)
                end = history[-1]
                rows.append(dict(cells=n, offset_cells=list(offset), curvature=method,
                                 pressure_error_pa=end["jump_pa"]-7.84, history=history))
    control = run(16, arc_method, (.25, .375), False)
    for obs in control:
        if max(abs(obs[k]) for k in ("jump_pa", "gas_area_change_m2", "peak_face_speed_m_s")) > 1.e-12:
            raise ArithmeticError("unforced equilibrium drifted")
    return dict(case=2, dt_s=.000125, steps=40, reference_jump_pa=7.84, reference_speed_m_s=0.,
                rows=rows, zero_tension_control=control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend", action="store_true", help="extend circular curvature across one aligned face")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(extend=args.extend)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
