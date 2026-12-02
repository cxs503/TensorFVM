"""Planar extension and reversal of a TP2D-area disk with exact ellipse cell averages."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfvm.twophase_gap.hysing_gate import interface_geometry
from tensorfvm.vof_plic import advect_plic, extend_plic
from tensorfvm.vof_verification.geometry import circle_alpha


def ellipse_fraction(size, length, centre, radius, stretch):
    """Pull each rectangular cell back under an area-preserving diagonal map."""
    cx, cy = centre
    return circle_alpha(size, size, length/stretch, length*stretch,
                        (cx/stretch, cy*stretch), radius)


def extension_faces(size, length, centre):
    """MAC curl of a streamfunction, exactly affine in the occupied central box."""
    h = length/size
    coords = torch.arange(size+1, dtype=torch.float64)*h
    def factor(x, axis_centre):
        # The compact taper leaves an affine core, then vanishes before the wall.
        reach = min(axis_centre, length-axis_centre)
        t = ((x.abs()-.1)/(reach-.1)).clamp(0., 1.)
        return x*(1.-t.square()*(3.-2.*t))
    x_factor = factor(coords-centre[0], centre[0])
    y_factor = factor(coords-centre[1], centre[1])
    psi = y_factor[:, None]*x_factor[None, :]
    return psi.diff(dim=0)/h, -psi.diff(dim=1)/h


def gas_loops(liquid, h):
    if float(liquid.min()) >= .5:
        return 0
    return len(interface_geometry(liquid, h, h)["gas_loops"])


def run(cpd, radius, method, *, courant=.35, remap=False, steps_per_doubling=None):
    length = .375
    h = .5/cpd
    size = round(length/h)
    if not 0. < courant <= 1. or not math.isclose(size*h, length) or not 0. < 4.*radius < .1:
        raise ValueError("use an aligned grid, a positive disk fitting the affine core and CFL in (0,1]")
    centre = (length/2+.23*h, length/2-.31*h)
    u, v = extension_faces(size, length, centre)
    speed = max(float(u.abs().max()), float(v.abs().max()))
    steps = max(1, math.ceil(math.log(2.)*speed/(courant*h)))
    if steps_per_doubling is not None:
        if not remap or steps_per_doubling < 1:
            raise ValueError("prescribed remap steps require affine remap and a positive count")
        steps = steps_per_doubling
    dt = math.log(2.)/steps
    initial = ellipse_fraction(size, length, centre, radius, 1.)
    alpha = 1.-initial
    samples = []
    for leg, (sign, stretch) in enumerate(((1., 2.), (1., 4.), (-1., 2.), (-1., 1.))):
        for i in range(steps):
            if remap:
                alpha = extend_plic(alpha, math.exp(sign*dt), (centre[0]/h, centre[1]/h), reconstruction=method)
            else:
                order = "yx" if (leg*steps+i)%2 else "xy"
                alpha = advect_plic(alpha, sign*u, sign*v, dt, h, h, order=order,
                                    conservative_bounds=True, split_compression=True, reconstruction=method)
        exact = ellipse_fraction(size, length, centre, radius, stretch)
        gas = 1.-alpha
        area = math.pi*radius**2
        samples.append(dict(time_s=(leg+1)*math.log(2.), stretch=stretch,
                            minor_diameter_cells=2.*radius/(h*stretch),
                            relative_area_error=float(gas.sum())*h*h/area-1.,
                            relative_cell_l1=float((gas-exact).abs().sum())*h*h/area,
                            peak_gas_fraction=float(gas.max()), exact_peak_gas_fraction=float(exact.max()),
                            observed_gas_loops=gas_loops(alpha,h),
                            reference_grid_loops=gas_loops(1.-exact,h)))
    return dict(cells_per_parent_diameter=cpd, radius_m=radius, centre_m=centre,
                transport="affine_remap" if remap else "split", reconstruction=method, steps_per_doubling=steps, dt_s=dt, peak_courant=speed*dt/h, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", choices=(16,32,64,128), default=(16,32,64,128))
    parser.add_argument("--courant", type=float, default=.35)
    parser.add_argument("--remap", action="store_true", help="apply the exact affine flow map at each step")
    parser.add_argument("--steps-per-doubling", type=int, help="override the affine remap frequency")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1]/"docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    reference = json.loads((directory/"hysing_shape_reference.json").read_text())["cases"]["2"]["TP2D"]
    area = reference["digitized_traces"][1]["chord_closed_area_m2"]
    radius = math.sqrt(area/math.pi)
    runs = [run(n, radius, method, courant=args.courant, remap=args.remap,
                steps_per_doubling=args.steps_per_doubling)
            for n in args.cpd for method in ("youngs", "elvira")]
    print(json.dumps(dict(source=reference["source"],runs=runs),indent=2,allow_nan=False))
