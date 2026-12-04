"""Measure cell-based vertical mixture momentum, gravity and pressure impulses in SI."""
import argparse
import json

import numpy as np

from scripts.verify_hysing_observed_wall_loads import boundary_quadrature
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
from tensorfvm.twophase_gap.wall_pressure import tank_pressure_load, tank_vertical_momentum


def interior_vertical_forces(pressure, density, dx, dy, gravity):
    """Sum pressure differences and gravity over the moving interior MAC faces in SI."""
    if pressure.shape != density.shape:
        raise ValueError("pressure and mixture density must share a grid")
    pressure_force = dx*(pressure[:-1]-pressure[1:]).sum().item()
    interior_weight = -.5*gravity*dx*dy*(density[:-1]+density[1:]).sum().item()
    return pressure_force,interior_weight


def measure(cells, scales, *, interior_faces=False):
    solver = make_hysing_rt0_solver(2,cells,unit_scales=scales,formulation="rt0_capillary",
                                    face_curvature="height_circular_resolved_extension",
                                    canonical_material_units=True,complementary_split_flux=True)
    dx,dy = solver.dx*scales.length_m, solver.dy*scales.length_m
    clock = scales.length_m/scales.velocity_m_s
    initial_momentum = 0.
    gravity_impulse = pressure_impulse = 0.
    max_force_error = max_momentum_error = 0.
    mac_pressure_impulse = mac_gravity_impulse = 0.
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
            if interior_faces:
                density = 1.+999.*alpha
                pf,gf = interior_vertical_forces(p,density,dx,dy,.98)
                # Telescoping and the two excluded half-cell strips give
                # independent checks on the interior-face quadrature.
                end_pressure = dx*(p[0]-p[-1]).sum().item()
                end_mass = .5*dx*dy*(density[0]+density[-1]).sum().item()
                if abs(pf-end_pressure)>1e-9 or abs(gf+.98*(state["mass_kg_per_m"]-end_mass))>1e-9:
                    raise ArithmeticError("interior-face and boundary-strip sums disagree")
                mac_pressure_impulse += dt*pf
                mac_gravity_impulse += dt*gf
            gravity_impulse-=.98*state["mass_kg_per_m"]*dt
            pressure_impulse-=wall*dt
        momentum=state["momentum_y_N_s_per_m"]-initial_momentum
        rows.append(dict(time_s=end,accepted_steps=steps,**state,wall_force_y_N_per_m=wall,
                         pressure_impulse_N_s_per_m=pressure_impulse,
                         gravity_impulse_N_s_per_m=gravity_impulse,
                         remainder_N_s_per_m=momentum-pressure_impulse-gravity_impulse))
        if interior_faces:
            rows[-1]["interior_face_control"] = dict(
                pressure_impulse_N_s_per_m=mac_pressure_impulse,
                gravity_impulse_N_s_per_m=mac_gravity_impulse,
                remainder_N_s_per_m=momentum-mac_pressure_impulse-mac_gravity_impulse,
                pressure_shift_N_s_per_m=mac_pressure_impulse-pressure_impulse,
                gravity_shift_N_s_per_m=mac_gravity_impulse-gravity_impulse)
    if max_force_error>1e-8 or max_momentum_error>1e-9:
        raise ArithmeticError("independent face quadrature or momentum sum failed")
    return dict(cells_per_diameter=cells,units=vars(scales),samples=rows,
                max_force_check_error_N_per_m=max_force_error,
                max_momentum_check_error_N_s_per_m=max_momentum_error)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells",nargs="+",type=int,default=[8,16,32])
    parser.add_argument("--interior-faces",action="store_true",help="compare pressure and gravity over interior MAC face volumes")
    args=parser.parse_args()
    runs=[measure(n,units,interior_faces=args.interior_faces) for n in args.cells for units in
          (HysingUnitScales(1.,1.,1.),HysingUnitScales(.5,.7,1000.))]
    print(json.dumps(runs,indent=2,allow_nan=False))
