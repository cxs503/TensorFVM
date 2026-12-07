"""Compare the polygonal velocity at matched fractional depth in circular shells."""
from decimal import Decimal as D, localcontext
import argparse
import json
from pathlib import Path
import numpy as np
from tensorfvm.annular import AnnularConfig, solve

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
root = parser.parse_args().output_dir
root.mkdir(parents=True, exist_ok=True)
limit = 0.02  # maximum absolute profile error divided by sampled reference peak
results = []
for gap in (0.2, 1e-4, 1e-8, 2**-40):
    for nr, nt in ((8, 32), (16, 64), (32, 128)):
        cfg = AnnularConfig(nr=nr, ntheta=nt, inner_radius_m=.75,
                            outer_radius_m=.75*(1+gap), pressure_gradient_pa_m=3.,
                            viscosity_pa_s=.125)
        run = solve(cfg)
        velocity = run['fields']['axial_velocity_m_s']
        with localcontext() as ctx:
            ctx.prec = 80
            a, b = map(D.from_float, (.75, cfg.outer_radius_m))
            width = (b-a)/nr
            ref = []
            for i in range(nr):
                lo = a+i*width
                hi = lo+width
                r = lo + width*(lo+2*hi)/(3*(lo+hi))
                ref.append(float(6*(b*b-r*r-(b*b-a*a)*(b/r).ln()/(b/a).ln())))
        err = float(np.abs(velocity-np.array(ref)[:,None]).max()/max(ref))
        residual = run['diagnostics']['true_production_relative_residual']
        passed = err < limit and residual < 2*cfg.linear_tolerance
        results.append(dict(gap=gap,nr=nr,nt=nt,limit=limit,error=err,passed=passed,
                            residual=residual))
        np.savez_compressed(root/f'annulus-profile-{gap}-{nr}.npz',velocity=velocity,reference=ref)
(root/'annulus-profile-summary.json').write_text(json.dumps(results,indent=2)+'\n')
for row in results: print(row['gap'],row['nr'],row['error'])
if not all(row['passed'] for row in results):
    raise SystemExit("Annular velocity profile or production residual exceeded its limit")
