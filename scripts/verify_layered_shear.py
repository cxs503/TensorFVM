"""Measure the MAC stress residual for an exact two-fluid planar shear."""
import argparse
import json
import math

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver
from tensorfvm.vof_plic import cut_area


def measure(cells, angle, ratio, offset, harmonic, plic_vertex=False, plic_normal=False, reconstruction="youngs", planar_shear=False):
    cfg = TwoPhaseConfig(enabled=True, sealed_pressure_gauge=True, top_atmosphere=False,
                         hysing_walls=True, conservative_viscous_stress=True,
                         harmonic_vertex_viscosity=harmonic or plic_vertex or planar_shear, plic_vertex_fraction=plic_vertex or planar_shear,
                         planar_shear_viscosity=planar_shear,
                         plic_normal_viscosity=plic_normal, plic_reconstruction=reconstruction, mu_liquid=ratio, mu_gas=1.)
    s = TwoPhaseSolver(GridConfig(nx=cells, ny=cells, height=1., length=1.), cfg)
    nx, ny = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    h = s.dx
    nodes = torch.arange(cells+1, dtype=s.u.dtype) * h - .5
    centres = nodes[:-1] + .5*h

    def distance(x, y):
        return nx*x[None, :] + ny*y[:, None] - offset*h

    # Liquid occupies the positive half-plane. Cell integrals are exact.
    threshold = -distance(nodes[:-1], nodes[:-1])
    s.set_alpha(1.-cut_area(nx*h, ny*h, threshold))

    def speed(x, y):
        d = distance(x, y)
        return torch.where(d > 0., d/ratio, d)

    # u = tangent * U(distance). Since mu*dU/dd = 1 in both layers,
    # the whole tensor mu*(grad u + grad u.T) is spatially constant.
    s.u[:] = -ny * speed(nodes, centres)
    s.v[:] = nx * speed(centres, nodes)
    fu, fv = s._hysing_stress_forces(s.u, s.v)
    # Exclude the mixed-wall closure: the infinite-layer solution supplies
    # boundary data different from the bubble problem. Force times h divided
    # by the imposed unit traction measures the local flux imbalance.
    defect = max(fu[2:-2, 2:-2].abs().max(), fv[2:-2, 2:-2].abs().max()).item()*h
    xx, yy, xy = s._hysing_stresses(s.u, s.v)
    exact = (-2.*nx*ny, 2.*nx*ny, nx*nx-ny*ny)
    errors = {name: float((field[2:-2, 2:-2]-target).abs().max())
              for name, field, target in zip(("xx", "yy", "xy"), (xx, yy, xy), exact)}
    return dict(planar_shear=planar_shear, max_stress_error_over_traction=errors, plic_normal=plic_normal, reconstruction=reconstruction,
                cells=cells, angle_degrees=angle, viscosity_ratio=ratio,
                offset_cells=offset, harmonic_vertex=harmonic or plic_vertex, plic_vertex=plic_vertex, peak_force_times_h_over_traction=defect)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--plic-normal", action="store_true")
    parser.add_argument("--reconstruction", choices=("youngs", "elvira"), default="youngs")
    parser.add_argument("--planar-shear", action="store_true")
    args = parser.parse_args()
    if min(args.cells) < 8:
        parser.error("--cells must be at least 8 for the interior stencil")
    rows = [measure(n, a, r, offset, harmonic, plic_vertex, args.plic_normal, args.reconstruction, args.planar_shear) for n in args.cells for r in (1., 10., 100.)
            for a in (0., 15., 30., 45.) for offset in (0., .25) for harmonic, plic_vertex in ([(True, True)] if args.planar_shear else [(False, False), (True, False), (True, True)])]
    print(json.dumps(rows, indent=2, allow_nan=False))
