"""Cross pressure predictors at twelve independently reproduced physical pressure peaks."""
import argparse
import json
import math
from pathlib import Path


from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_peak_curvature_replay import peak_states, response


def measure(clock_record, phase_reference):
    rows = []
    for (si, other_alpha, other_uv, sample), reference in zip(peak_states(clock_record), phase_reference, strict=True):
        if sample['time_s'] != reference['time_s']:
            raise ArithmeticError('phase-only control is at a different time')
        results = {}
        for method in ('resolved', 'weighted_frame'):
            curvature = 'height_circular_' + method + '_extension'
            base = response(si, si.alpha, curvature)
            phase = response(si, other_alpha, curvature) - base
            velocity = response(si, si.alpha, curvature, carrier=other_uv) - base
            both = response(si, other_alpha, curvature, carrier=other_uv) - base
            total = both-both.mean()
            variance = total.square().mean()
            metrics = {}
            for name, diff in (('phase',phase), ('velocity',velocity), ('interaction',both-phase-velocity)):
                centered = diff-diff.mean()
                metrics[name] = dict(rms_Pa=centered.square().mean().sqrt().item(),
                                     covariance_share=((centered*total).mean()/variance).item() if variance else None)
            if variance and not math.isclose(sum(m['covariance_share'] for m in metrics.values()),1.,abs_tol=1e-10):
                raise ArithmeticError('pressure covariance shares do not sum to unity')
            if not math.isclose(reference['next_pressure'][method]['mean_free_rms_Pa'], metrics['phase']['rms_Pa'],
                                rel_tol=1e-9, abs_tol=1e-13):
                raise ArithmeticError('phase-only replay differs from independent regression')
            results[method] = dict(joint_mean_free_rms_Pa=variance.sqrt().item(), components=metrics)
        rows.append(dict(**sample, pressure=results))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clock_record',type=Path)
    p.add_argument('phase_reference',type=Path)
    p.add_argument('--check-against',type=Path)
    args = p.parse_args()
    rows = measure(json.loads(args.clock_record.read_bytes()),json.loads(args.phase_reference.read_bytes()))
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
