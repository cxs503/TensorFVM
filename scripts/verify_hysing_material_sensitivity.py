"""Perturb the binary material coefficients individually at a fixed physical density unit."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

from scripts.verify_hysing_moving_pressure import SpecificClockTrial
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, make_hysing_solver


MATERIALS = ("rho_gas", "mu_gas", "mu_liquid", "sigma")


def measure(cells, duration, selected):
    def make(names):
        def factory(grid, config):
            values = {name: math.nextafter(getattr(config, name), 0.) for name in names}
            return SpecificClockTrial(grid, replace(config, **values))
        return make_hysing_solver(2,cells,"plic",solver_type=factory,exact_disc=True,
                                  material_momentum=True,relative_material_momentum=True,conservative_stress=True,
                                  harmonic_vertex=True,curvature="height_parabola",unit_scales=HysingUnitScales(1.,1.,1000.))

    control = make(())
    names = MATERIALS if selected=="all" else (selected,)
    perturbed = make(names)
    errors = dict(fraction=0.,velocity_m_s=0.,pressure_Pa=0.)
    first, steps = None, 0
    while control.time < duration:
        dt=min(control.stable_time_step(), perturbed.stable_time_step(), duration-control.time)
        control.step(dt)
        perturbed.step(dt)
        steps+=1
        current=dict(fraction=(control.alpha-perturbed.alpha).abs().max().item(),
                     velocity_m_s=max((control.u-perturbed.u).abs().max().item(),
                                      (control.v-perturbed.v).abs().max().item()),
                     pressure_Pa=1000.*(control.p-perturbed.p).abs().max().item())
        for field in errors:
            errors[field]=max(errors[field],current[field])
        if first is None and current["fraction"] > 1e-8:
            first=dict(step=steps,time_s=control.time)
    return dict(cells_per_diameter=cells,time_s=control.time,accepted_shared_steps=steps,
                changed=selected,coefficients={k:[getattr(control.props,k).hex(),getattr(perturbed.props,k).hex()] for k in MATERIALS},
                peak=errors,endpoint=current,first_fraction_difference_above_1e_8=first)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells",type=int,default=8)
    p.add_argument("--duration",type=float,default=3.)
    p.add_argument("--changed",choices=(*MATERIALS,"all"),required=True)
    p.add_argument("--check-against",type=Path)
    a=p.parse_args()
    if not math.isfinite(a.duration) or a.duration<=0: p.error("positive finite duration required")
    r=measure(a.cells,a.duration,a.changed)
    if a.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        rows=[row for row in json.loads(a.check_against.read_text()) if (row['cells_per_diameter'],row['time_s'],row['changed'])==(a.cells,a.duration,a.changed)]
        if len(rows)!=1: p.error('expected one matching material perturbation')
        compare(r,rows[0])
    print(json.dumps(r,indent=2,allow_nan=False))
