"""Test local phase-velocity reconstruction on an identifiable affine background."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorfvm.material_momentum import phase_velocities


def measure(pattern, slip, velocity_unit, floor, *, affine_background=False):
    x, y = torch.meshgrid(torch.linspace(-1, 1, 23, dtype=torch.float64),
                          torch.linspace(-1, 1, 21, dtype=torch.float64), indexing="xy")
    if pattern == "smooth":
        fraction = .5 + .48*torch.sin(2.5*x+.5*y)*torch.cos(2*y-.4*x)
    else:
        fraction = torch.where(x+.3*y > 0, torch.full_like(x,.75), torch.full_like(x,.25))
        fraction[:, ::4] = .5
    liquid = .15 + .28*x - .19*y
    gas = liquid + slip
    mixture = liquid + slip*fraction
    vgas, vliquid = phase_velocities(mixture / velocity_unit, fraction, fraction_rms_floor=floor,
                                   affine_background=affine_background)
    # Compare only where both target velocities are within the solver's bounds.
    inside = (torch.minimum(gas, liquid) >= mixture.min()) & (torch.maximum(gas, liquid) <= mixture.max())
    inside[[0,-1], :] = False
    inside[:, [0,-1]] = False
    n_envelope = int(inside.sum())
    offsets = [(dx,dy) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy]
    fit_errors = []
    for j,i in inside.nonzero().tolist():
        a = [[dx, dy, float(fraction[j+dy,i+dx] - fraction[j,i])] for dx,dy in offsets]
        b = [float(mixture[j+dy,i+dx] - mixture[j,i]) for dx,dy in offsets]
        coeff, _, rank, _ = np.linalg.lstsq(a,b,rcond=None)
        if rank < 3:
            inside[j,i] = False
        else:
            fit_errors.append(abs(coeff[2]-slip))
    errors = torch.maximum((vgas*velocity_unit-gas).abs(), (vliquid*velocity_unit-liquid).abs())[inside]
    closure = (fraction*vgas + (1.-fraction)*vliquid)*velocity_unit - mixture
    return dict(**({"affine_background": True} if affine_background else {}),pattern=pattern, slip_m_s=slip, velocity_unit_m_s=velocity_unit, fraction_rms_floor=floor,
                interior_faces=(len(x)-2)*(x.shape[1]-2), envelope_faces=n_envelope,
                identifiable_faces=len(fit_errors), rank_deficient_faces=n_envelope-len(fit_errors),
                solver_max_phase_error_m_s=float(errors.max()),
                solver_rms_phase_error_m_s=float(errors.square().mean().sqrt()),
                mixture_closure_max_m_s=float(closure.abs().max()), reference_max_slip_error_m_s=max(fit_errors))


def study(*, affine_background=False):
    return [measure(p,s,u,f,affine_background=affine_background) for p in ("smooth","piecewise") for s in (0.,.12)
            for u in (1.,.7) for f in (0.,.03)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--affine-background", action="store_true")
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    rows = study(affine_background=args.affine_background)
    if args.check_against:
        archived = json.loads(args.check_against.read_text())
        for actual, old in zip(rows,archived,strict=True):
            for k in actual:
                if k == "reference_max_slip_error_m_s":
                    # LAPACK estimates for a near-zero residual vary by platform.
                    np.testing.assert_allclose(actual[k],old[k],atol=5e-13,rtol=0.)
                elif isinstance(actual[k],float):
                    np.testing.assert_allclose(actual[k],old[k],atol=2e-14,rtol=1e-12)
                elif actual[k] != old[k]:
                    raise ValueError(f"patch metadata mismatch for {k}")
    print(json.dumps(rows,indent=2,allow_nan=False))
