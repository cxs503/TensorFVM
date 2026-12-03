"""Measure gas-weighted rise speed including both gradients of the MAC field."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.vof_plic import linear_half_face_velocities, reconstruct_gas_moments
from tensorfvm.vof_verification.geometry import circle_cell_moments
if __package__:
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_native_moment_flux import terminal_solver
else:
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_native_moment_flux import terminal_solver


def speeds(gas, moments, u, v, dx, dy):
    _, endpoints = linear_half_face_velocities(u, v, endpoints=True)
    result = {}
    for name, velocity, first in (("cell_mean", v, None), ("normal_linear", v, moments),
                                  ("affine", endpoints, moments)):
        row = bubble_metrics(1.-gas, dx, dy, vertical_face_velocity=velocity,
                             centered_gas_moments=first, compute_circularity=False)
        result[name] = row["rise_velocity"]
    return result


def disk_control(nx, ny):
    lx, ly = 1., 2.
    xc, yc, radius = .401, .723, .193
    offset, shear, extension = .25, 1.7, -.35
    dx, dy = lx/nx, ly/ny
    f, m = circle_cell_moments(nx, ny, lx, ly, (xc, yc), radius)
    x = (torch.arange(nx, dtype=f.dtype)+.5)*dx
    y = torch.arange(ny+1, dtype=f.dtype)*dy
    v = offset+shear*x+extension*y[:, None]
    u = -extension*torch.arange(nx+1, dtype=f.dtype).expand(ny, -1)*dx
    return dict(nx=nx, ny=ny, dx_m=dx, dy_m=dy, centre_m=[xc,yc], radius_m=radius,
                velocity_coefficients=[offset,shear,extension], exact_m_s=offset+shear*xc+extension*yc,
                speeds_m_s=speeds(f, m, u, v, dx, dy))


def terminal(directory, n):
    return observe_terminal(directory, terminal_solver(n))


def observe_terminal(directory, s):
    first = reconstruct_gas_moments(s.alpha)
    measured = speeds(1.-s.alpha, first, s.u, s.v, s.dx, s.dy)
    reference = {}
    for name, table, _, hashes in records(directory, 2):
        if not table[0, 0] <= s.time <= table[-1, 0]:
            raise ValueError("terminal observation outside the reference history")
        speed = float(np.interp(s.time, table[:, 0], table[:, 4]))
        reference[name] = dict(rise_m_s=speed, errors_m_s={k:v-speed for k,v in measured.items()},
                               files_sha256=hashes)
    return dict(cpd=s.nx//2, time_s=s.time, measured_m_s=measured, reference=reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, nargs="+", default=[16,32])
    args = parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps(dict(source=SOURCE, disks=[disk_control(n, n+3) for n in (9,17,33)],
                          hysing=[terminal(args.directory,n) for n in args.cpd]),indent=2,allow_nan=False))
