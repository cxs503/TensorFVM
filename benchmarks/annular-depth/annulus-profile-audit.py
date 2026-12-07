"""Compare the polygonal velocity at matched fractional depth in circular shells."""
from decimal import Decimal as D, localcontext
import json
from pathlib import Path
import numpy as np
from tensorfvm.annular import AnnularConfig, solve

root = Path(__file__).parent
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
        results.append(dict(gap=gap,nr=nr,nt=nt,limit=limit,error=err,passed=err<limit,
                            residual=run['diagnostics']['true_production_relative_residual']))
        np.savez_compressed(root/f'annulus-profile-{gap}-{nr}.npz',velocity=velocity,reference=ref)
(root/'annulus-profile-summary.json').write_text(json.dumps(results,indent=2)+'\n')
for row in results: print(row['gap'],row['nr'],row['error'])
