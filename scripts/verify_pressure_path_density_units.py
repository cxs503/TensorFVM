"""Verify that changing the density unit preserves a layered strip's effective mass."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import torch

from tensorfvm.vof_plic import pressure_strip_face_densities


def measure():
    rows = []
    for exponent in (-1050,-1025,-1010,0,995,1013):
        gas = math.ldexp(1., exponent)
        liquid = math.ldexp(1000., exponent)
        for axis in (0,1):
            for fraction in (0.,.125,.5,.875,1.):
                field = torch.zeros((7,9),dtype=torch.float64)
                layers = field if axis == 0 else field.T
                k = len(layers)//2
                layers[:k] = 1.
                layers[k] = fraction
                tr = pressure_strip_face_densities(field,liquid,gas,width=1.)[axis]
                mass = float((tr if axis == 0 else tr.T)[k,2])
                # Use rational arithmetic for the reference and round only once
                # to the float64 face density available in this unit system.
                f = Fraction(fraction)
                ref = float(1/(f/Fraction(liquid)+(1-f)/Fraction(gas)))
                value = math.ldexp(mass,-exponent) if math.isfinite(mass) else None
                restored_ref = math.ldexp(ref,-exponent)
                error = None if value is None else abs(value/restored_ref-1.)
                rows.append(dict(density_exponent=exponent,axis=axis,liquid_fraction=fraction,
                                 restored_reference=restored_ref,restored_mass=value,
                                 finite_positive=mass>0. and math.isfinite(mass),relative_error=error))
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    rows=measure()
    if args.check_against and rows != json.loads(args.check_against.read_text()):
        parser.exit(1,"pressure path units differ from the archived measurements\n")
    print(json.dumps(rows,indent=2,allow_nan=False))
