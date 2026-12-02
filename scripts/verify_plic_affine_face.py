"""Compare PLIC fluxes against line integrals across an oblique planar interface."""
import json
import math

from scipy.integrate import quad
import torch

from tensorfvm.vof_plic import advect_plic, cut_area


def exact_flux(nx, ny, offset, first, last):
    # At y, material crosses between x=-C(y) and the face x=0.
    slope = last - first
    def width(y):
        velocity = first + slope*y
        left, right = sorted((-velocity, 0.))
        level = offset - ny*(y-.5)
        if abs(nx) < 1.e-14:
            liquid = right-left if level >= 0. else 0.
        elif nx > 0.:
            liquid = max(0., min(right, level/nx) - left)
        else:
            liquid = max(0., right - max(left, level/nx))
        return math.copysign(liquid, velocity)

    # A piecewise affine integrand changes branch at zero speed, at the
    # stationary face crossing, and at the moving strip-edge crossing.
    roots = ((-first, slope), (offset+.5*ny, ny),
             (offset+.5*ny+nx*first, ny-nx*slope))
    points = [a/b for a,b in roots if abs(b) > 1.e-14 and 0. < a/b < 1.]
    return quad(width, 0., 1., points=points, epsabs=1.e-14)[0]


def measure():
    grid = torch.arange(8, dtype=torch.float64)
    errors = {method: [] for method in ("centre", "half", "affine")}
    for angle in (0, 23, 45, 79, 90, 127, 169, 223, 270, 317):
        nx, ny = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for offset in (-.12, .04, .23):
            alpha = cut_area(nx, ny, offset - nx*(grid[None, :]-4) - ny*(grid[:, None]-3.5))
            for first, last in ((.31,.31), (.07,.79), (.58,-.26), (-.72,.13)):
                reference = exact_flux(nx, ny, offset, first, last)
                mean = .5*(first+last)
                for method, values in (("centre", mean), ("half", ((first+mean)/2,(last+mean)/2)),
                                       ("affine", (first,last))):
                    dims = () if method == "centre" else (2,)
                    u = alpha.new_empty((8,9)+dims)
                    u[...] = alpha.new_tensor(values)
                    v = alpha.new_zeros((9,8)+dims)
                    ledger = {}
                    advect_plic(alpha, u, v, 1., 1., 1., reconstruction="elvira",
                                flux_ledger=ledger, conservative_bounds=True,
                                half_face_velocities=method=="half", linear_face_flux=method=="affine")
                    liquid = mean - float(ledger["gas_flux_x"][3,4])
                    errors[method].append(liquid-reference)
    return {name: dict(cases=len(e), max_abs=max(map(abs,e)),
                       rms=math.sqrt(sum(x*x for x in e)/len(e))) for name,e in errors.items()}


if __name__ == "__main__":
    print(json.dumps(measure(),indent=2,allow_nan=False))
