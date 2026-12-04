"""Check Hysing RT0 command-line reference scales against both published test cases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.check_hysing_centroid_feedback import compare


def measure(trajectory, *, pressure_scales=False):
    rows = []
    for case, eotvos, density_ratio, viscosity_ratio in ((1, 10., 10., 10.), (2, 125., 1000., 100.)):
        for length, speed, density in ((1., 1., 1.), (.5, .7, 1000.), (.37, .43, 823.)):
            command = [sys.executable, '-m', 'tensorfvm.twophase_gap.hysing_rt0', str(trajectory),
                       '--case', str(case), '--cpd', '8', '--end', '.01', '--formulation', 'rt0_capillary',
                       '--canonical-material-units', '--reference-quantities', '--length-unit', str(length),
                       '--velocity-unit', str(speed), '--density-unit', str(density)]
            if pressure_scales:
                command.append("--pressure-scales")
            run = json.loads(subprocess.check_output(command))
            if run['accepted_steps'] < 1:
                raise ArithmeticError('expected the command to advance the solver')
            values = run['reference_quantities']
            expected = dict(diameter_m=.5, gravity_velocity_m_s=.7, gravity_time_s=5./7.,
                            liquid_inertial_pressure_Pa=490., reynolds=35., eotvos=eotvos,
                            liquid_to_gas_density=density_ratio, liquid_to_gas_viscosity=viscosity_ratio,
                            computational_time_unit_s=length/speed, computational_pressure_unit_Pa=density*speed**2)
            if pressure_scales:
                # Direct SI substitutes from Table I: rho_l*g*D, rho_l*g*H,
                # (rho_l-rho_g)*g*D and sigma/R for the initial circle.
                values = run["pressure_scales"]
                expected = dict(liquid_inertial_pressure_Pa=490., full_liquid_head_Pa=1960.,
                                diameter_buoyancy_pressure_Pa=441. if case == 1 else 489.51,
                                initial_laplace_jump_Pa=98. if case == 1 else 7.84)
            if values.keys() != expected.keys():
                raise ValueError('unexpected reference quantity schema')
            actual = np.array([values[k] for k in expected])
            exact = np.array(list(expected.values()))
            np.testing.assert_allclose(actual, exact, rtol=2.e-14, atol=0.)
            rows.append(dict(case=case, base_units=[length,speed,density], reported=values,
                             maximum_relative_error=float(abs(actual/exact-1.).max()),
                             reference_sha256=run['reference_sha256']))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectory',type=Path)
    p.add_argument('--check-against',type=Path)
    p.add_argument("--pressure-scales", action="store_true", help="check the four physical pressure scales")
    args=p.parse_args()
    rows=measure(args.trajectory, pressure_scales=args.pressure_scales)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
