"""Compare geometric strip bounds with independent linear programs and disk areas."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from tensorfvm.vof_plic import phase_strip_moment_bounds
from scripts.verify_hysing_isolated_flux import centred_disk_flux


def linear_program(gas, centre, width, lower, upper):
    # Integrate 1 and x exactly in each bin. Add the extremal pack boundaries
    # to a uniform grid so both extremizers belong to the feasible LP space.
    split = 1.-width
    edges = list(np.linspace(0.,1.,33)) + [split]
    for mass in (lower,upper):
        outside=gas-mass
        edges.extend([outside,split-outside,split+mass,1.-mass])
    x=np.unique(np.clip(edges,0.,1.))
    dx=np.diff(x)
    # Unknown area in each bin, constrained by its available width.
    constraints=np.stack([np.ones_like(dx),(x[1:]+x[:-1])/2])
    objective=(x[:-1]>=split).astype(float)
    def solve(sign):
        opt=linprog(sign*objective,A_eq=constraints,b_eq=[gas,gas*centre],
                    bounds=list(zip(np.zeros_like(dx),dx)),method="highs",
                    options={"primal_feasibility_tolerance":1e-10,
                             "dual_feasibility_tolerance":1e-10})
        if not opt.success:
            raise ArithmeticError(opt.message)
        return sign*opt.fun
    return [solve(1),solve(-1)]


def measure(archive):
    data=json.loads(archive.read_bytes())
    cell,=data["cells"]
    g=cell["gas_fraction"]
    rows=[]
    for centre in (.25,.5,.75):
        for item in cell["cases"]:
            width=item["courant"]
            low,high=(float(v) for v in phase_strip_moment_bounds(g,g*(centre-.5),width))
            lp=linear_program(g,centre,width,low,high)
            np.testing.assert_allclose([low,high],lp,atol=2e-10,rtol=0.)
            # In local disk coordinates the right-hand cut is x=1-C-centre.
            disk=centred_disk_flux(g,width+centre-.5)
            if not low-1e-14 <= disk <= high+1e-14:
                raise ArithmeticError("analytic disk escaped moment bounds")
            rows.append(dict(centre=centre,courant=width,lower=low,upper=high,lp=lp,disk=disk))
    return dict(archived_cell=[cell["row"],cell["column"]],gas_fraction=g,
                area_scale_m2=data["cell_width_m"]**2,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(measure(p.parse_args().archive),indent=2,allow_nan=False))
