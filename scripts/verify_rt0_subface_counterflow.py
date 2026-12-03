"""Compare phase flux with the exact integral for opposing wet and dry half-face velocities."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_subfaces import make_hysing_subface_solver


def control(axis, wet, sign):
    solver = make_hysing_subface_solver(2, 8)
    alpha = torch.zeros_like(solver.alpha)
    j, i = 12, 6
    u = solver.u.new_zeros((*solver.u.shape, 2))
    v = solver.v.new_zeros((*solver.v.shape, 2))
    if axis == "x":
        alpha[:j, :] = 1.
        alpha[j, :] = wet
        u[j, 1:-1, 0], u[j, 1:-1, 1] = sign, -sign
    else:
        alpha[:, :i] = 1.
        alpha[:, i] = wet
        v[1:-1, i, 0], v[1:-1, i, 1] = sign, -sign
    solver.set_alpha(alpha)
    solver._accepted_profiles = (u, v)
    courant = .2
    solver._advect_vof(courant * solver.dx)
    gas = solver.plic_flux_ledger["gas_flux_"+axis][j, i].item()
    # Dry region is [wet,1] along the face, split at 1/2.
    gas_exact = sign * courant * (max(.5-wet, 0.) - (1.-max(.5, wet)))
    return dict(axis=axis, wet_fraction=wet, first_strip_sign=sign, courant=courant,
                mean_velocity=0., gas_flux=gas, exact_gas_flux=gas_exact,
                absolute_error=abs(gas-gas_exact))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = [control(axis, wet, sign) for axis in ("x","y") for wet in (.3,.5,.7) for sign in (-1,1)]
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
