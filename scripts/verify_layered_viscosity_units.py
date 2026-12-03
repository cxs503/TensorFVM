"""Check phase-mixture viscosity against constant-traction Couette layers."""
import argparse
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path

import torch

from tensorfvm.two_phase_vof import mixture_viscosity


def measure():
    fractions = [0., .125, .5, .875, 1.]
    rows = []
    for dtype, exponents in [(torch.float32, [-95, -60, 0, 60, 95]),
                             (torch.float64, [-600, -110, 0, 110, 600])]:
        for exponent in exponents:
            unit = 2. ** exponent
            for liquid, gas in [(10., .125), (.125, 10.)]:
                a = torch.tensor(fractions, dtype=dtype)
                raw = mixture_viscosity(a, liquid / unit, gas / unit)
                with localcontext() as ctx:
                    ctx.prec = 80
                    # Unit total thickness, unit imposed slip, common shear traction.
                    expected = [float(1 / (Decimal(f) / Decimal(liquid) +
                                           (1 - Decimal(f)) / Decimal(gas))) for f in fractions]
                restored = [float(x) * unit for x in raw]
                finite = all(math.isfinite(v) for v in restored)
                rows.append(dict(dtype=str(dtype), exponent=exponent, liquid_pa_s=liquid,
                                 gas_pa_s=gas, liquid_fractions=fractions,
                                 analytic_viscosity_pa_s=expected,
                                 restored_viscosity_pa_s=[x if math.isfinite(x) else None for x in restored],
                                 max_relative_error=max(abs(x/y-1) for x,y in zip(restored,expected)) if finite else None))
    return rows


if __name__ == "__main__":
    from scripts.check_hysing_centroid_feedback import compare
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
