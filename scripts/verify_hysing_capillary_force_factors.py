"""Separate curvature and phase-gradient terms of the frozen Case 2 face-force change."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import SI
from tensorfvm.two_phase_curvature import adaptive_height_curvature
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def factors(alpha, solver):
    solver.set_alpha(alpha)
    if solver.tp.csf_mixed_cell_weighting or solver.tp.csf_right_angle_sidewalls:
        raise ValueError("benchmark requires arithmetic face averaging and unreflected curvature")
    kappa = adaptive_height_curvature(alpha, solver.dx, solver.dy,
                                      smoothing=solver.tp.csf_smoothing,
                                      parabola_fallback=True, resolved_donors=True)
    sigma = solver.props.sigma
    solver._csf_face_forces()
    axes = []
    for axis, spacing, native in zip((1, 0), (solver.dx, solver.dy), solver._rt0_face_force):
        size = alpha.size(axis) - 1
        left = kappa.narrow(axis, 0, size)
        right = kappa.narrow(axis, 1, size)
        coefficient = sigma * (left + right) / 2
        gradient = torch.diff(alpha, dim=axis) / spacing
        native = torch.from_numpy(native)
        torch.testing.assert_close(coefficient * gradient, native, rtol=1e-13, atol=1e-11)
        axes.append((coefficient, gradient, native))
    return axes


def measure(state):
    solver = make_hysing_rt0_solver(2, 24, unit_scales=SI, formulation="rt0_capillary",
                                    canonical_material_units=True,
                                    face_curvature="height_circular_resolved_extension")
    samples = [factors(torch.from_numpy(state[key].copy()), solver)
               for key in ("si_alpha", "restored_alpha")]
    channels = {}
    for axis, first, second in zip(("horizontal", "vertical"), *samples):
        k0, g0, f0 = first
        k1, g1, f1 = second
        force = f1 - f0
        curvature = (k1 - k0) * ((g0 + g1) / 2)
        gradient = (g1 - g0) * ((k0 + k1) / 2)
        torch.testing.assert_close(curvature + gradient, force, rtol=1e-12, atol=1e-10)
        channels[axis] = tuple(x.flatten() for x in (force, curvature, gradient))
    channels["combined"] = tuple(torch.cat(x) for x in zip(*channels.values()))
    result = {}
    for axis, (force, curvature, gradient) in channels.items():
        energy = force.dot(force).item()
        result[axis] = dict(faces=force.numel(), rms_N_m3=force.square().mean().sqrt().item(),
                            max_abs_N_m3=force.abs().max().item(),
                            curvature_share=force.dot(curvature).item()/energy if energy else None,
                            gradient_share=force.dot(gradient).item()/energy if energy else None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    with np.load(args.state, allow_pickle=False) as state:
        result = measure(state)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
