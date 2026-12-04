"""Verify offset gas disk area and two transported moments by vertical slice integration."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from tensorfvm.vof_plic import disk_strip_moments


def integrate(area, centre, width, axis, positive):
    cx, cy = centre
    radius = math.sqrt(area / math.pi)
    xlo, xhi, ylo, yhi = 0., 1., 0., 1.
    if axis == 1:
        xlo, xhi = (1.-width, 1.) if positive else (0., width)
    else:
        ylo, yhi = (1.-width, 1.) if positive else (0., width)
    lo, hi = max(xlo, cx-radius), min(xhi, cx+radius)
    if lo >= hi:
        return np.zeros(3)

    def slice_integrals(x):
        half = math.sqrt(max(0., radius**2 - (x-cx)**2))
        low, high = max(ylo, cy-half), min(yhi, cy+half)
        height = max(0., high-low)
        return np.array([height, (x-.5)*height, (.5*(low+high)-.5)*height])

    breaks = []
    for cut in (ylo, yhi):
        if abs(cut-cy) < radius:
            span = math.sqrt(radius**2 - (cut-cy)**2)
            breaks.extend(p for p in (cx-span, cx+span) if lo < p < hi)
    return quad_vec(slice_integrals, lo, hi, points=breaks, epsabs=1e-14, epsrel=1e-12)[0]


def measure(path):
    archive = json.loads(path.read_bytes())
    area = archive["cells"][0]["gas_fraction"]
    rows = []
    for centre in ((.25, .625), (.5, .5), (.75, .375)):
        for axis in (0, 1):
            for positive in (False, True):
                coordinate = centre[1-axis]
                middle = 1.-coordinate if positive else coordinate
                for width in (0., middle-.01, middle, middle+.01, 1.):
                    cap, moment = disk_strip_moments(area, centre, width, axis=axis, positive=positive)
                    actual = [float(cap), *moment.tolist()]
                    reference = integrate(area, centre, width, axis, positive)
                    np.testing.assert_allclose(actual, reference, atol=1e-14, rtol=1e-11)
                    rows.append(dict(centre=centre, axis=axis, positive=positive, width=width,
                                     area_and_moments=actual, quadrature=reference.tolist()))
    return dict(gas_fraction=area, cell_width_m=archive["cell_width_m"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(measure(parser.parse_args().archive), indent=2, allow_nan=False))
