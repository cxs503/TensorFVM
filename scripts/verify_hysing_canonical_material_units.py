"""Compare two independently stepped Hysing runs at fixed length and velocity units."""
import argparse
import hashlib
import json

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def run(case, cells, length, speed, density, end, planar, canonical, *, transport_reconstruction="youngs"):
    unit_time = length / speed
    reference = make_hysing_rt0_solver(case, cells, unit_scales=HysingUnitScales(length, speed, 1.),
                                        canonical_material_units=canonical, planar_viscous_stress=planar,
                                        transport_reconstruction=transport_reconstruction)
    trial = make_hysing_rt0_solver(case, cells, unit_scales=HysingUnitScales(length, speed, density),
                                   canonical_material_units=canonical, planar_viscous_stress=planar,
                                   transport_reconstruction=transport_reconstruction)
    peak = dict(time_s=0., fraction=0., velocity_m_s=0., pressure_pa=0.)
    clocks = [hashlib.sha256(), hashlib.sha256()]
    counts = [0, 0]
    end_units = end / unit_time
    while reference.time < end_units or trial.time < end_units:
        for i, solver in enumerate((reference, trial)):
            if solver.time < end_units:
                solver.step(min(solver.stable_time_step(), end_units - solver.time))
                clocks[i].update(np.asarray(solver.time * unit_time, dtype="<f8").tobytes())
                counts[i] += 1
        peak['time_s'] = max(peak['time_s'], abs(reference.time - trial.time) * unit_time)
        peak['fraction'] = max(peak['fraction'], (reference.alpha - trial.alpha).abs().max().item())
        for key in ('u', 'v'):
            diff = (getattr(reference, key) - getattr(trial, key)).abs().max().item()
            peak['velocity_m_s'] = max(peak['velocity_m_s'], diff * speed)
        error = (reference.p - trial.p * density).abs().max().item() * speed**2
        peak['pressure_pa'] = max(peak['pressure_pa'], error)
    options = {"transport_reconstruction": transport_reconstruction} if transport_reconstruction != "youngs" else {}
    return dict(**options, case=case, cells_per_diameter=cells, length_unit_m=length, velocity_unit_m_s=speed,
                density_units_kg_m3=[1., density], canonical_material_units=canonical, planar_stress=planar,
                endpoint_s=end, accepted_steps=counts, clocks_sha256=[x.hexdigest() for x in clocks],
                peak_step_index_difference=peak,
                final_fraction_sha256=[hashlib.sha256(s.alpha.numpy().astype("<f8").tobytes()).hexdigest()
                                       for s in (reference, trial)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, choices=(1, 2), default=2)
    parser.add_argument('--cells', type=int, default=8)
    parser.add_argument('--length', type=float, default=1.)
    parser.add_argument('--velocity', type=float, default=1.)
    parser.add_argument('--density', type=float, default=999.)
    parser.add_argument('--end', type=float, default=3.)
    parser.add_argument('--planar', action='store_true')
    parser.add_argument('--transport-reconstruction', choices=('youngs', 'elvira', 'lvira'), default='youngs')
    parser.add_argument('--legacy', action='store_true')
    parser.add_argument('--check-against')
    args = parser.parse_args()
    if not np.isfinite(args.end) or args.end <= 0.:
        parser.error('use a positive finite endpoint')
    result = run(args.case, args.cells, args.length, args.velocity, args.density, args.end,
                 args.planar, not args.legacy, transport_reconstruction=args.transport_reconstruction)
    if args.check_against:
        with open(args.check_against) as stream:
            compare(result, json.load(stream))
    print(json.dumps(result, indent=2, allow_nan=False))
