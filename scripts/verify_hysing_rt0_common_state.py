"""Locate one-step dimensional-covariance errors along the native Case 2 trajectory."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def instrument(solver):
    """Capture the predictor before the in-place velocity update and its material increment."""
    capture = {}
    transport = solver._plic_momentum_increment
    projection = solver._projection_pressure

    def momentum(*args):
        result = transport(*args)
        capture["material_increment_m_s"] = tuple(x.clone() for x in result)
        return result

    def pressure(u, v, dt):
        capture["predictor_m_s"] = (u.clone(), v.clone())
        return projection(u, v, dt)

    solver._plic_momentum_increment = momentum
    solver._projection_pressure = pressure
    return capture


def fields(solver, capture):
    return dict(**capture, fraction=(solver.alpha,), velocity_m_s=(solver.u, solver.v),
                pressure_Pa=(solver.p,), capillary_force_N_m3=tuple(torch.from_numpy(f) for f in solver._rt0_face_force))


def measure(cells, end, scales, *, case=2, face_curvature="height_circular_extended"):
    if not math.isfinite(end) or not 0. < end <= 3.:
        raise ValueError("end must be in (0, 3] physical seconds")
    one = HysingUnitScales(1., 1., 1.)
    def make(units):
        return make_hysing_rt0_solver(case, cells, formulation="rt0_capillary", unit_scales=units,
                                      face_curvature=face_curvature, canonical_material_units=True)
    native, other = make(one), make(scales)
    native_fields, other_fields = instrument(native), instrument(other)
    length, speed, density = scales.length_m, scales.velocity_m_s, scales.density_kg_m3
    clock, pressure = length / speed, density * speed**2
    # Canonical face forces are assembled with a fixed density unit of 1 kg/m³.
    factors = dict(material_increment_m_s=speed, predictor_m_s=speed, fraction=1.,
                   velocity_m_s=speed, pressure_Pa=pressure, capillary_force_N_m3=speed**2 / length)
    peaks = {}
    max_stable_step_difference = 0.
    while native.time < end:
        start = native.time
        if other._plic_sweeps != native._plic_sweeps or other.tp.advect_material_slip:
            raise RuntimeError("replay requires matched sweep parity without carried phase slip")
        other.set_alpha(native.alpha.clone())
        other.u, other.v, other.p = native.u / speed, native.v / speed, native.p / pressure
        other.time = start / clock
        stable = native.stable_time_step()
        max_stable_step_difference = max(max_stable_step_difference, abs(stable - other.stable_time_step() * clock))
        dt = min(stable, end-start)
        native.step(dt)
        other.step(dt / clock)
        si, converted = fields(native, native_fields), fields(other, other_fields)
        for key, factor in factors.items():
            max_error = max(float((a - b * factor).abs().max()) for a,b in zip(si[key], converted[key], strict=True))
            if not math.isfinite(max_error):
                raise ArithmeticError(f"nonfinite discrepancy in {key}")
            if key not in peaks or max_error > peaks[key]["max_abs"]:
                peaks[key] = dict(max_abs=max_error, step=len(native.history), start_s=start, end_s=native.time)
    result = dict(case=case, cells=cells, end_s=native.time, accepted_steps=len(native.history),
                unit_scales=vars(scales), max_stable_step_difference_s=max_stable_step_difference, maxima=peaks)
    if face_curvature != "height_circular_extended":
        result["face_curvature"] = face_curvature
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(1, 2), default=2)
    parser.add_argument("--face-curvature", choices=("height_circular_extended", "height_circular_resolved_extension", "height_circular_length_extension", "height_circular_angular_extension", "height_circular_local_length_extension", "height_circular_length_weighted_frame_extension", "height_circular_facet_midpoint_extension", "height_circular_integrated_segment_extension", "height_circular_projected_average_extension", "height_circular_limited_extension", "height_circular_tangent_force_extension", "height_circular_arc_average_extension", "height_circular_weighted_frame_extension", "height_circular_opposite_extension"),
                        default="height_circular_extended")
    parser.add_argument("--cells", type=int, default=8)
    parser.add_argument("--end", type=float, default=3.)
    parser.add_argument("--units", type=float, nargs=3, default=(.5,.7,1000.),
                        metavar=("LENGTH_M", "SPEED_M_S", "DENSITY_KG_M3"))
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.cells, args.end, HysingUnitScales(*args.units),
                     case=args.case, face_curvature=args.face_curvature)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
