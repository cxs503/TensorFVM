"""Compare balanced CSF face work with the discrete gradient of the exact disk pressure."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_capillary_wave_geometry import cosine_fractions
from tensorfvm.two_phase_curvature import adaptive_height_curvature
from tensorfvm.two_phase_vof import balanced_csf_face_forces
from tensorfvm.vof_verification.geometry import circle_alpha


def measure(*, extend=False):
    arc_method = "height_circular_extended" if extend else "height_circular"
    radius, sigma = .25, 1.96
    rows = []
    for n in (8, 16, 32):
        h = 2*radius/n
        for offset in ((0., 0.), (.25, .375)):
            centre = tuple(.5+v*h for v in offset)
            liquid = 1-circle_alpha(2*n, 4*n, 1., 2., centre, radius)
            gradients = [liquid.diff(dim=axis)/h for axis in (1, 0)]
            jump = -sigma/radius
            for method in ("height_parabola", arc_method):
                forces = balanced_csf_face_forces(liquid, sigma, h, h, curvature=method,
                                                  mixed_cell_weighting=True)
                errors = [f-jump*g for f,g in zip(forces, gradients)]
                # Least-squares pressure error against the discrete indicator gradient.
                pressure_rms = (sum(e.square().sum() for e in errors) /
                                sum(g.square().sum() for g in gradients)).sqrt()
                rows.append(dict(cells_per_diameter=n, offset_cells=list(offset), method=method,
                                 jump_error_rms_pa=float(pressure_rms),
                                 max_force_error_N_m3=max(float(e.abs().max()) for e in errors)))
    waves = []
    amplitude, phase, k = .07, .31, 2*math.pi
    for n in (32, 64, 128):
        h = 1/n
        alpha = cosine_fractions(n, amplitude, k, phase)
        theta = k*(torch.arange(n, dtype=alpha.dtype)+.5)*h+phase
        exact = amplitude*k*k*theta.cos()/(1+(amplitude*k*theta.sin()).square())**1.5
        weights = alpha*(1-alpha)
        weights[:, :4] = weights[:, -4:] = 0.
        for circular in (False, True):
            field = adaptive_height_curvature(alpha, h, h, parabola_fallback=True, circular_graph=circular, extend_circular_graph=circular and extend)
            rms = (weights*(field-exact).square()).sum().div(weights.sum()).sqrt()
            waves.append(dict(cells_per_wavelength=n, circular_graph=circular, curvature_rms_per_m=float(rms)))
    return dict(wave_amplitude_m=amplitude, wave_phase_rad=phase, wavelength_m=1., wave_rows=waves,
                radius_m=radius, surface_tension_N_m=sigma, liquid_minus_gas_pa=-sigma/radius, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend", action="store_true", help="extend graph curvature to adjacent unsupported interface cells")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(extend=args.extend)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
