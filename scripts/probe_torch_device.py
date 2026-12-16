#!/usr/bin/env python3
"""Run a real stencil, a pressure solve and one flow sweep on a selected device."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from run_standalone_suboff import digest, write_report


def exercise(g):
    import torch
    from tensorfvm.torch_suboff import Flow, Pressure, take

    # Build the RHS via oriented face fluxes, not Pressure.matvec.
    exact = torch.sin(g.c[:, 0])+.4*g.c[:, 1]-.7*g.c[:, 2]
    errors = []
    for modulation in (0., .3):
        d = g.coeff*(1+modulation*torch.sin(3*g.fc[:, 0]))*(g.internal | g.outlet)
        rhs = g.integrate(d*(take(exact, g.a)-torch.where(g.outlet, 0., take(exact, g.b))))
        op = Pressure(g, d)
        x = torch.zeros_like(exact)
        for _ in range(5):
            x, _, _ = op.solve(x, rhs)
        errors.append(((x-exact).square().sum()/exact.square().sum()).sqrt().item())
    f = Flow(g)
    row = f.step()
    # Standalone CPU, 24x8x18, Re_L=13218056.809580836, cold start, sweep 1.
    reference = (2.30676765808252, .233610616613672)
    drag = [abs(value/ref-1) for value, ref in zip(row[1:3], reference)]
    for x in (f.u, f.p, f.k, f.omega, f.nut, f.phi, f.nutw, f.yp):
        if x.device != g.device or x.dtype != g.dtype:
            raise RuntimeError('field changed device or precision')
    bound = 1e-6 if g.dtype == torch.float64 else 1e-3
    return dict(pressure_relative_l2=errors, pressure_limit=bound, first_drag=row[0],
                first_drag_component_relative_errors=drag, component_limit=.001,
                passed=all(e < bound for e in errors) and all(e < .001 for e in drag))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--dtype', choices=['float32', 'float64'], default='float64')
    parser.add_argument('--output', type=Path, required=True, help='new directory for probe results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(TMPDIR=str(args.output.resolve()), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    result = dict(schema='tensorfvm.torch-probe/v1', requested_device=args.device,
                  requested_dtype=args.dtype, passed=False, scope='operators and one cold sweep only')
    path = args.output/'probe.json'
    write_report(path, result)
    try:
        import torch
        from tensorfvm.torch_device import resolve_device, device_info
        from tensorfvm.standalone_audit import read_grid
        from tensorfvm.standalone_mesh import body_grid, write_grid
        from tensorfvm.torch_suboff import Grid

        dtype = getattr(torch, args.dtype)
        device = resolve_device(args.device, dtype=dtype)
        result.update(device_info(device, dtype))
        with TemporaryDirectory(dir=args.output) as folder, torch.no_grad():
            grid = Path(folder)/'mesh.grid'
            write_grid(grid, body_grid(24, 8, 18))
            result.update(grid_sha256=digest(grid))
            result.update(exercise(Grid(read_grid(grid), device, dtype)))
    except (ValueError, RuntimeError, OSError, ImportError, AttributeError, TypeError) as exc:
        result.update(error=str(exc))
    write_report(path, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
