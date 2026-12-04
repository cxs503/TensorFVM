"""Replay curvature rules on a common carrier and two independently evolved phases."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import BUBBLE, SI, endpoint
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def capture():
    arrays = {}
    for label, scale in (('si', SI), ('restored', BUBBLE)):
        s = endpoint(scale, 3.)
        arrays[label+'_alpha'] = s.alpha.numpy().copy()
        arrays[label+'_u_m_s'] = (s.u*scale.velocity_m_s).numpy()
        arrays[label+'_v_m_s'] = (s.v*scale.velocity_m_s).numpy()
        arrays[label+'_p_Pa'] = (s.p*(scale.density_kg_m3*scale.velocity_m_s**2)).numpy()
    return arrays


def replay(data, reference, *, weighted_frame=False):
    # Reuse the SI carrier from the same endpoint for both phase inputs.
    def following(phase, method):
        s = make_hysing_rt0_solver(2,24,unit_scales=SI,formulation='rt0_capillary',
                                   canonical_material_units=True,face_curvature=method)
        s.time = 3.
        s.set_alpha(torch.from_numpy(data[phase+'_alpha'].copy()))
        s.u = torch.from_numpy(data['si_u_m_s'].copy())
        s.v = torch.from_numpy(data['si_v_m_s'].copy())
        s.step(.0001)
        return s.p
    measured = float(abs(data['si_p_Pa'] - data['restored_p_Pa']).max())
    if abs(measured-reference['prior_raw_max_Pa']) > 1.e-9:
        raise ArithmeticError('saved pressure fields disagree with the physical endpoint')
    names = ('resolved','length','angular','local_length','opposite')
    if weighted_frame:
        names += ('weighted_frame',)
    result = []
    for name in names:
        method = 'height_circular_'+name+'_extension'
        difference = following('restored',method)-following('si',method)
        metrics = pressure_difference_metrics(difference,.5/24)
        if name=='resolved':
            compare(metrics, reference['next_pressure']['phase_only'])
        result.append(dict(curvature=method, **metrics))
    return dict(duration_s=3., cells_per_diameter=24, next_step_s=.0001,
                endpoint_pressure_max_Pa=measured, phase_response=result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path,help='three-second crossed-state reference record')
    p.add_argument('state',type=Path,help='paired physical fields in NPZ format')
    p.add_argument('--capture',action='store_true',help='integrate both independent trajectories and save state')
    p.add_argument('--check-state',type=Path,help='compare all saved arrays with a second capture')
    p.add_argument('--weighted-frame', action='store_true', help='also apply resolved donors with a facet-weighted fallback frame')
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    ref=json.loads(args.reference.read_bytes())
    if isinstance(ref,list):
        ref, = [r for r in ref if r['duration_s']==3.]
    if args.capture:
        np.savez_compressed(args.state,**capture())
    with np.load(args.state,allow_pickle=False) as data:
        if args.check_state:
            with np.load(args.check_state,allow_pickle=False) as other:
                if set(data.files)!=set(other.files):
                    raise ValueError('capture fields differ')
                for key in data.files:
                    np.testing.assert_array_equal(data[key],other[key])
        result=replay(data,ref,weighted_frame=args.weighted_frame)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
