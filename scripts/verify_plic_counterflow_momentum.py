"""One-step finite-volume reference for tangential momentum in opposed parallel streams."""
import argparse
import json

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver
from tensorfvm.vof_plic import advect_plic


def measure(ratio, axis, mixed_face):
    n = 16
    config = TwoPhaseConfig(enabled=True, rho_liquid=ratio, rho_gas=1., top_atmosphere=False,
                            sealed_pressure_gauge=True, hysing_walls=True, vof_scheme="plic",
                            momentum_advection=True, momentum_advection_scheme="plic_mass",
                            plic_half_face_velocities=True, directional_plic_momentum=True)
    solver = TwoPhaseSolver(GridConfig(nx=n, ny=n, length=1., height=1.), config)
    alpha = torch.ones_like(solver.alpha)
    pulse = alpha.new_zeros(n)
    pulse[5:10] = 1.
    tangential = pulse[:, None].expand(n, n+1)
    across = tangential[..., None].expand(n, n+1, 2)
    normal = alpha.new_ones((n+1, n, 2))
    if mixed_face:
        # Uniform density, both streams cross each individual normal face.
        normal[..., 1] = -1.
        rho_plus = rho_minus = ratio
    else:
        # Pure liquid forward and pure gas backward in alternate columns.
        # Each tangential dual cell has half its width in each material.
        alpha[:, 1::2] = 0.
        normal[:, 1::2, :] = -1.
        rho_plus, rho_minus = ratio, 1.
    u, v, order = across, normal, "yx"
    if axis == "x":
        u, v, alpha, order = normal.transpose(0, 1), across.transpose(0, 1), alpha.T, "xy"
    c = .25
    h = solver.dx
    dt = c*h
    moved = advect_plic(alpha, u, v, dt, h, h, order=order, conservative_bounds=True, split_compression=True,
                        half_face_velocities=True, flux_ledger=solver.plic_flux_ledger)
    density = 1.+(ratio-1.)*moved
    ru = .5*(density[:, :-1]+density[:, 1:])
    rv = .5*(density[:-1]+density[1:])
    expected = pulse + c*(rho_plus*(pulse.roll(1)-pulse)+rho_minus*(pulse.roll(-1)-pulse))/(rho_plus+rho_minus)
    result = {}
    for name, directional in (("net", False), ("directional", True)):
        solver.tp.directional_plic_momentum = directional
        du, dv = solver._plic_momentum_increment(u.mean(dim=-1), v.mean(dim=-1), dt, ru, rv)
        measured = pulse + (du[:, n//2] if axis == "y" else dv[n//2])
        result[name] = dict(max_velocity_error_m_s=float((measured-expected).abs().max()),
                            relative_momentum_drift=float(measured.sum()/pulse.sum()-1.),
                            minimum_m_s=float(measured.min()), maximum_m_s=float(measured.max()))
    return dict(axis=axis, within_face=mixed_face, density_ratio=ratio, courant=c, **result)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps([measure(ratio, axis, mixed) for mixed in (False, True)
                      for axis in ("x", "y") for ratio in (1., 10., 1000.)], indent=2, allow_nan=False))
