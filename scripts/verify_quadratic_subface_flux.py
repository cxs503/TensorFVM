"""Integrate a reversing quadratic normal displacement across a partly wet PLIC face."""
import argparse
import json

import torch

from tensorfvm.vof_plic import advect_plic


def primitive(y):
    """Integral from zero of 0.8 (y − 0.23)(y − 0.74)."""
    return .8*y*(y*y/3 - (.23+.74)*y/2 + .23*.74)


def measure(count, axis, *, quadratic=False):
    if count < 1 or axis not in ("x", "y"):
        raise ValueError("expected positive strip count and x or y axis")
    a = torch.tensor([1., 1., .3, 0., 0.], dtype=torch.float64)[:, None].expand(5, 8)
    size = 3 if quadratic else count
    u, v = a.new_zeros((5, 9, size)), a.new_zeros((6, 8, size))
    if quadratic:
        y = a.new_tensor([0., .5, 1.])
        u[2] = .8*(y-.23)*(y-.74)
    else:
        edges = torch.linspace(0., 1., count+1, dtype=a.dtype)
        u[2] = primitive(edges).diff()*count
    if axis == "y":
        a, u, v = a.T, v.transpose(0, 1), u.transpose(0, 1)
    ledger = {}
    advect_plic(a, u, v, 1., 1., 1., subface_velocities=not quadratic, quadratic_face_flux=quadratic, flux_ledger=ledger)
    # The lower 30% of the face is wet; the two phases have the same
    # transverse profile in both donors. Exact positive contributions occupy
    # [0,0.23] in liquid and [0.74,1] in gas.
    exact = dict(liquid_positive=primitive(.23), gas_positive=primitive(1.)-primitive(.74),
                 gas_flux=primitive(1.)-primitive(.3))
    values = {k:float(ledger[k+"_"+axis][2, 3] if axis=="x" else ledger[k+"_"+axis][3, 2])
              for k in exact}
    return dict(strips=None if quadratic else count, axis=axis, computed=values, exact=exact,
                absolute_errors={k:abs(values[k]-v) for k,v in exact.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strips", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--quadratic", action="store_true", help="integrate the continuous quadratic profile")
    args = parser.parse_args()
    print(json.dumps([measure(n, axis, quadratic=args.quadratic) for n in ([1] if args.quadratic else args.strips) for axis in ("x", "y")], indent=2, allow_nan=False))
