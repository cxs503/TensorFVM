"""Resolve mass- and volume-weighted velocities after a tangential pressure impulse."""
import argparse
from fractions import Fraction
import json
from math import isclose
from pathlib import Path

import torch

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def check(actual, expected):
    if not isclose(actual, float(expected), abs_tol=2.e-14, rel_tol=2.e-13):
        raise ValueError(f"observed {actual}, expected {expected}")


def measure():
    rows = []
    dt = .125
    for case, gas in ((1, 100), (2, 1)):
        liquid = 1000
        for parallel in (False, True):
            solver = make_hysing_solver(case, 8, "plic", pressure_parallel_paths=parallel,
                                        pressure_link_width=1. if parallel else None)
            for axis in (0, 1):
                for numerator in (0, 1, 4, 7, 8):
                    f = Fraction(numerator, 8)
                    layers = torch.zeros_like(solver.alpha)
                    view = layers if axis == 0 else layers.T
                    middle = len(view) // 2
                    view[:middle], view[middle] = 1., float(f)
                    solver.set_alpha(layers)
                    cell = torch.arange(view.shape[1], dtype=layers.dtype)
                    distance = solver.dy if axis else solver.dx
                    coords = (cell * distance).expand_as(view)
                    rho = f * liquid + (1-f) * gas
                    for impulse in (-1, 1):
                        # A prescribed pressure correction tests the face operator in isolation.
                        pressure = (-impulse / dt) * (coords.T if axis else coords)
                        corrected = solver._velocity_correction(
                            torch.zeros_like(solver.u), torch.zeros_like(solver.v), pressure, dt)
                        face = corrected[axis].T if axis else corrected[axis]
                        speed = float(face[middle, face.shape[1] // 2])
                        gas_speed, liquid_speed = Fraction(impulse, gas), Fraction(impulse, liquid)
                        volume_speed = f * liquid_speed + (1-f) * gas_speed
                        mass_speed = impulse / rho
                        check(speed, volume_speed if parallel else mass_speed)
                        # Convert the measured volume velocity to mass velocity using exact phase slip.
                        weight_gas = (1-f) * gas / rho
                        slip = gas_speed - liquid_speed
                        shift = (weight_gas - (1-f)) * slip
                        momentum = rho * (speed + float(shift) if parallel else speed)
                        check(momentum, impulse)
                        rows.append(dict(case=case, axis="xy"[axis], liquid_fraction=float(f),
                                         pressure_impulse_Pa_s_m=impulse,
                                         pressure_mass="parallel" if parallel else "arithmetic",
                                         corrected_face_m_s=speed, volume_mean_m_s=float(volume_speed),
                                         mass_mean_m_s=float(mass_speed), gas_minus_liquid_m_s=float(slip),
                                         momentum_if_mass_mean_kg_m2_s=float(rho)*speed,
                                         momentum_after_conversion_kg_m2_s=float(momentum)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
