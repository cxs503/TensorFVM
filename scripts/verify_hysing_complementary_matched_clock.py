"""Compare independent adaptive trajectories with a converted run using the native accepted steps."""
import argparse
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import BUBBLE, SI
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def make(scale, complementary, *, cells=8, reconstruction="youngs"):
    return make_hysing_rt0_solver(2,cells,unit_scales=scale,formulation='rt0_capillary',
                                  transport_reconstruction=reconstruction,
                                  complementary_split_flux=complementary,canonical_material_units=True,
                                  face_curvature='height_circular_resolved_extension')


def differences(native, other):
    pressure = native.p-other.p*(BUBBLE.density_kg_m3*BUBBLE.velocity_m_s**2)
    return dict(pressure=pressure_difference_metrics(pressure,native.dx),raw_max_Pa=pressure.abs().max().item(),
                velocity_max_m_s=max((getattr(native,k)-getattr(other,k)*BUBBLE.velocity_m_s).abs().max().item()
                                     for k in ('u','v')),
                fraction_max=(native.alpha-other.alpha).abs().max().item())


def run(mode, expected):
    native, replay, free = make(SI,mode), make(BUBBLE,mode), make(BUBBLE,mode)
    time_unit = BUBBLE.length_m / BUBBLE.velocity_m_s
    largest_ratio = max_replay_clock_error = 0.
    samples = []
    while native.time < 3.:
        dt = min(native.stable_time_step(),3.-native.time)
        converted_dt = dt/time_unit
        largest_ratio = max(largest_ratio,converted_dt/replay.stable_time_step())
        replay.step(converted_dt)
        native.step(dt)
        max_replay_clock_error = max(max_replay_clock_error,abs(native.time-replay.time*time_unit))
        if native.time >= (len(samples)+1)*.25:
            samples.append(dict(time_s=native.time,**differences(native,replay)))
    end = 3./time_unit
    while free.time < end:
        free.step(min(free.stable_time_step(),end-free.time))
    independent = differences(native,free)
    if len(samples)!=12 or max_replay_clock_error>1.e-11 or native._plic_sweeps!=replay._plic_sweeps:
        raise ArithmeticError('replayed physical clock does not match every accepted native step')
    if not math.isclose(independent['raw_max_Pa'],expected['final_pressure_difference_Pa'],rel_tol=1.e-9,abs_tol=1.e-12):
        raise ArithmeticError('independent control trajectory disagrees with archived endpoint')
    return dict(complementary_split_flux=mode,si_steps=native._plic_sweeps,independent_steps=free._plic_sweeps,
                replay_steps=replay._plic_sweeps,maximum_time_error_s=max_replay_clock_error,
                maximum_ratio_to_replay_stable_step=largest_ratio,replay=samples,independent_endpoint=independent)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path)
    p.add_argument('complementary',type=Path)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    rows=[]
    for mode,path in ((False,args.original),(True,args.complementary)):
        expected, = [r for r in json.loads(path.read_bytes()) if r['cells_per_diameter']==8 and r['duration_s']==3.
                     and r['density_unit_kg_m3']==1000. and r['velocity_unit_m_s']==.7 and r['length_unit_m']==.5
                     and r.get('complementary_split_flux',False)==mode]
        rows.append(run(mode,expected))
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
