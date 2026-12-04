"""Measure cell-based vertical mixture momentum, gravity and pressure impulses in SI."""
import argparse
import json

import numpy as np

from scripts.verify_hysing_observed_wall_loads import boundary_quadrature
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
from tensorfvm.twophase_gap.wall_pressure import tank_pressure_load, tank_vertical_momentum


def measure(cells, scales):
    solver = make_hysing_rt0_solver(2,cells,unit_scales=scales,formulation="rt0_capillary",
                                    face_curvature="height_circular_resolved_extension",
                                    canonical_material_units=True,complementary_split_flux=True)
    dx,dy = solver.dx*scales.length_m, solver.dy*scales.length_m
    clock = scales.length_m/scales.velocity_m_s
    initial_momentum = 0.
    gravity_impulse = pressure_impulse = 0.
    max_force_error = max_momentum_error = 0.
    rows = []
    steps = 0
    for end in (.025,.05,.1):
        end_clock=end/clock
        while solver.time < end_clock:
            previous=solver.time
            solver.step(min(solver.stable_time_step(),end_clock-solver.time))
            dt=(solver.time-previous)*clock
            steps+=1
            alpha=solver.alpha
            v=solver.v*scales.velocity_m_s
            p=solver.p*(scales.density_kg_m3*scales.velocity_m_s**2)
            state=tank_vertical_momentum(alpha,v,dx,dy,1000.,1.)
            wall=tank_pressure_load(p,dx,dy)["force_y_N_per_m"]
            # Independent face sum distributes half of each adjacent cell mass
            # onto the shared MAC face, including the two one-sided end faces.
            mass=(1.+999.*alpha.numpy())*dx*dy
            face_mass=np.pad(mass/2,((0,1),(0,0)))+np.pad(mass/2,((1,0),(0,0)))
            ref_momentum=float(np.sum(face_mass*v.numpy()))
            ref_wall=boundary_quadrature(p.numpy(),dx,dy)["force_y_N_per_m"]
            max_momentum_error=max(max_momentum_error,abs(state["momentum_y_N_s_per_m"]-ref_momentum))
            max_force_error=max(max_force_error,abs(wall-ref_wall))
            gravity_impulse-=.98*state["mass_kg_per_m"]*dt
            pressure_impulse-=wall*dt
        momentum=state["momentum_y_N_s_per_m"]-initial_momentum
        rows.append(dict(time_s=end,accepted_steps=steps,**state,wall_force_y_N_per_m=wall,
                         pressure_impulse_N_s_per_m=pressure_impulse,
                         gravity_impulse_N_s_per_m=gravity_impulse,
                         remainder_N_s_per_m=momentum-pressure_impulse-gravity_impulse))
    if max_force_error>1e-8 or max_momentum_error>1e-9:
        raise ArithmeticError("independent face quadrature or momentum sum failed")
    return dict(cells_per_diameter=cells,units=vars(scales),samples=rows,
                max_force_check_error_N_per_m=max_force_error,
                max_momentum_check_error_N_s_per_m=max_momentum_error)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells",nargs="+",type=int,default=[8,16,32])
    args=parser.parse_args()
    runs=[measure(n,units) for n in args.cells for units in
          (HysingUnitScales(1.,1.,1.),HysingUnitScales(.5,.7,1000.))]
    print(json.dumps(runs,indent=2,allow_nan=False))
