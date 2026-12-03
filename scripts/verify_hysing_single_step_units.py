"""Measure local density-unit defects along the native full-tank trajectory."""
import argparse
import json
import math
from pathlib import Path

from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, make_hysing_solver


def measure(cpd, duration, density):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")

    def make(scale):
        return make_hysing_solver(2, cpd, 'plic', unit_scales=scale, conservative_stress=True,
                                  material_momentum=True, exact_disc=True, harmonic_vertex=True,
                                  curvature='height_parabola', pressure_link_width=1.,
                                  pressure_parallel_paths=True)

    native = make(None)
    restored = make(HysingUnitScales(1., 1., density))
    if native.tp.warm_start_pressure:
        raise ValueError('the comparison needs a cold pressure solve at each step')
    snapshots = [{}, {}]
    peaks = {}

    def capture(solver, record):
        transport = solver._plic_momentum_increment
        projection = solver._projection_pressure

        def advect(*args):
            values = transport(*args)
            record['momentum_increment_m_s'] = tuple(value.clone() for value in values)
            return values

        def project(u, v, dt):
            record['predictor_m_s'] = (u.clone(), v.clone())
            value = projection(u, v, dt)
            record['pressure_correction_Pa'] = (value.clone(),)
            return value

        solver._plic_momentum_increment = advect
        solver._projection_pressure = project

    for solver, record in zip((native, restored), snapshots):
        capture(solver, record)

    steps = 0
    while native.time < duration:
        if native.time != restored.time or native._plic_sweeps != restored._plic_sweeps:
            raise RuntimeError("the native and converted PLIC sweeps are out of phase")
        restored.set_alpha(native.alpha.clone())
        restored.u, restored.v, restored.p = native.u.clone(), native.v.clone(), native.p / density
        dt = min(native.stable_time_step(), duration-native.time)
        steps += 1
        for solver, record in zip((native, restored), snapshots):
            solver.step(dt)
            if not solver.cg_diagnostics['converged']:
                raise RuntimeError('pressure projection did not converge')
            record.update(alpha=(solver.alpha,), velocity_m_s=(solver.u,solver.v),
                          pressure_Pa=(solver.p,), face_density_kg_m3=solver._projection_face_densities())
        for key, values in snapshots[0].items():
            factor = density if key in ('pressure_Pa','pressure_correction_Pa','face_density_kg_m3') else 1.
            peak = max((a - factor*b).abs().max().item()
                       for a, b in zip(values, snapshots[1][key], strict=True))
            if not math.isfinite(peak):
                raise ValueError(f"nonfinite local defect in {key}")
            if key not in peaks or peak > peaks[key]['abs_error']:
                peaks[key] = dict(abs_error=peak,time_s=native.time,step=steps)

    return dict(cells_per_diameter=cpd,density_unit_kg_m3=density,time_s=native.time,
                steps=steps,maximum_local_defect=peaks)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpd',type=int,default=8)
    p.add_argument('--duration',type=float,default=.5)
    p.add_argument('--density',type=float,default=1000.)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    report=measure(args.cpd,args.duration,args.density)
    if args.check_against and report != json.loads(args.check_against.read_text()):
        p.exit(1,'One-step density-unit defects differ from the archive\n')
    print(json.dumps(report,indent=2,allow_nan=False))
