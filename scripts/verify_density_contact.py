"""One-step momentum balance across a translating two-density contact."""
import argparse
import json

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver
from tensorfvm.vof_plic import advect_plic


def measure(ratio, courant, order):
    # Periodic uniform transport in x. The interface and tangential velocity
    # jump are independent of y. Only the native advective operator is sampled.
    n = 16
    mesh = GridConfig(nx=n, ny=n, length=1., height=1.)
    config = TwoPhaseConfig(enabled=True, rho_liquid=ratio, rho_gas=1., mu_liquid=0., mu_gas=0.)
    solver = TwoPhaseSolver(mesh, config)
    alpha = torch.zeros_like(solver.alpha)
    alpha[:, 4:12] = 1.
    solver.set_alpha(alpha)
    solver.u.fill_(1. if courant > 0. else -1.)
    solver.v[:] = alpha[0]
    dt = abs(courant) * solver.dx
    ledger = {}
    moved = advect_plic(alpha, solver.u, solver.v, dt, solver.dx, solver.dy,
                        conservative_bounds=True, split_compression=True, flux_ledger=ledger)
    _, adv_v = solver._advective_accel(order=order)
    v_native = solver.v[n//2, 1:-1] - dt*adv_v[n//2-1]
    i = torch.arange(n, dtype=alpha.dtype)
    liquid_width = (torch.minimum(i+1., i.new_tensor(12.+courant))
                      - torch.maximum(i, i.new_tensor(4.+courant))).clamp(0., 1.)
    # Liquid initially travels at tangential speed 1; gas travels at 0.
    # The exact volume-integrated tangential momentum is therefore rho_l*alpha.
    expected = ratio * liquid_width[1:-1]
    rho = 1. + (ratio-1.) * moved[n//2, 1:-1]
    native_error = rho*v_native - expected
    # At either vertical boundary of the translating slab the donor is pure.
    # Multiplying its velocity by the actual integrated PLIC mass flux gives
    # an independent flux-form control on the same tangential dual row.
    mass_flux = ratio*courant + (1.-ratio)*ledger["gas_flux_x"][n//2]
    face = torch.arange(1, n)
    upwind = face-1 if courant > 0 else face
    momentum_flux = mass_flux[1:-1] * alpha[n//2, upwind]
    conserved = ratio*alpha[n//2, 1:-1] - momentum_flux.diff()
    return dict(density_ratio=ratio, signed_courant=courant, advection_order=order,
                max_volume_fraction_error=float((moved[n//2]-liquid_width).abs().max()),
                native_relative_total_momentum_error=float(native_error.sum()/expected.sum()),
                native_max_local_error_over_liquid_momentum=float(native_error.abs().max()/ratio),
                flux_control_max_local_error_over_liquid_momentum=float((conserved-expected).abs().max()/ratio))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    runs = [measure(r, c, order) for r in (1., 10., 1000.) for c in (-0.25, 0.25) for order in (1, 2)]
    print(json.dumps(dict(runs=runs), indent=2, allow_nan=False))
