"""Check positive row rescaling against frozen spectra and independently sampled rise speeds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_initial_stress_spectrum import solver, viscous_spectrum
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, compare_hysing_trajectory


def measure(directory, histories):
    frozen = []
    for path in histories:
        raw = path.read_bytes()
        data = json.loads(raw)
        cells = data['cpd']
        alpha = torch.tensor(data['terminal_liquid_fraction'],dtype=torch.float64)
        if data['case'] != 2 or data['time_s'][-1] != 3. or alpha.shape != (4*cells,2*cells):
            raise ValueError('expected full-tank Case 2 terminal liquid fractions')
        s = solver(2, cells, HysingUnitScales(1.,1.,1.))
        s.set_alpha(alpha)
        rate, baseline, _ = viscous_spectrum(s,.5/cells,1.,.1)
        candidates = []
        previous = baseline
        for count in (0,1,2,4):
            s.tp.viscous_bound_iterations = count
            bound = s._stress_viscous_rate()
            if not rate*(1.-1.e-12) <= bound <= previous*(1.+1.e-14):
                raise ArithmeticError('rescaled row bound failed the independent spectrum check')
            candidates.append(2./bound)
            previous = bound
        frozen.append(dict(cells=cells, transport=data.get('transport_reconstruction','youngs'),
                           history_sha256=hashlib.sha256(raw).hexdigest(),
                           euler_limit_s=2./rate, viscous_candidates_s=candidates))

    curves, hashes = {}, {}
    for group, table, _, digest in records(directory,2):
        times = [.025,.05,.075,.1]
        values = np.interp(times, table[:,0], table[:,4])
        curves[group] = {'rise_velocity_m_s': list(zip(times,values,strict=True))}
        hashes[group] = digest
    runs = []
    for cells in (8,16):
        for count in (0,4):
            s = make_hysing_rt0_solver(2,cells,formulation='rt0_capillary',
                                       viscous_bound_iterations=count,
                                       face_curvature='height_circular_resolved_extension')
            rows = compare_hysing_trajectory(s,curves,.1)
            rms = float(np.sqrt(np.mean([r['signed_errors']['youngs']**2 for r in rows])))
            runs.append(dict(cells=cells, iterations=count, accepted_steps=len(s.history),
                             sampled_speed_rms_m_s=rms, samples=rows))
    return dict(iterations=[0,1,2,4], frozen=frozen, reference_sha256=hashes, runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('references',type=Path)
    parser.add_argument('histories',type=Path,nargs='+')
    parser.add_argument('--check-against',type=Path)
    args = parser.parse_args()
    result = measure(args.references,args.histories)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
