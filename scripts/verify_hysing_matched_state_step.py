"""Change units for one rest-start step on the same physical interface geometry."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def step(alpha, scale):
    solver = make_hysing_rt0_solver(2,24,unit_scales=scale,formulation="rt0_capillary",
                                    face_curvature="height_circular_resolved_extension",
                                    canonical_material_units=True)
    solver.set_alpha(alpha.clone())
    dt_s = 1e-4
    solver.step(dt_s*scale.velocity_m_s/scale.length_m)
    if abs(solver.time*scale.length_m/scale.velocity_m_s-dt_s)>1e-16:
        raise ArithmeticError("step did not reach the common physical endpoint")
    return (solver.alpha, solver.u*scale.velocity_m_s, solver.v*scale.velocity_m_s,
            solver.p*(scale.density_kg_m3*scale.velocity_m_s**2))


def measure(assets):
    rows=[]
    for name in ('liquid','gas','youngs','elvira'):
        if name in ('liquid','gas'):
            alpha=torch.full((96,48),float(name=='liquid'),dtype=torch.float64)
        else:
            file=('case2_curvature_resolved_history_24.json' if name=='youngs'
                  else 'case2_resolved_elvira_history_24.json')
            state=json.loads((assets/file).read_bytes())
            if (state['case'],state['cpd'],state['time_s'][-1])!=(2,24,3.):
                raise ValueError("unexpected source geometry")
            alpha=torch.tensor(state['terminal_liquid_fraction'],dtype=torch.float64)
        si=step(alpha,HysingUnitScales(1.,1.,1.))
        for length,speed,rho in ((.5,.7,1000.),(.37,.43,823.)):
            sc=step(alpha,HysingUnitScales(length,speed,rho))
            h=.5/24
            pressure=pressure_difference_metrics(si[3]-sc[3],h)
            row=dict(state=name,length_m=length,velocity_m_s=speed,density_kg_m3=rho,
                     pressure=pressure,raw_pressure_max_Pa=(si[3]-sc[3]).abs().max().item(),
                     velocity_max_difference_m_s=max((si[i]-sc[i]).abs().max().item() for i in (1,2)),
                     fraction_max_difference=(si[0]-sc[0]).abs().max().item())
            if name in ('liquid','gas'):
                density=1000. if name=='liquid' else 1.
                # Hydrostatic slope is independent of the pressure gauge.
                row['hydrostatic_slope_error_Pa_m']=max(
                    max((p.diff(dim=0)/h+density*.98).abs().max().item(),
                        (p.diff(dim=1)/h).abs().max().item()) for p in (si[3],sc[3]))
                row['stationary_velocity_max_m_s']=max(s[i].abs().max().item() for s in (si,sc) for i in (1,2))
                if row['hydrostatic_slope_error_Pa_m']>1e-4 or row['stationary_velocity_max_m_s']>1e-9:
                    raise ArithmeticError("uniform hydrostatic reference failed")
            rows.append(row)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('assets',type=Path)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    rows=measure(args.assets)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
