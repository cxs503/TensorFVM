"""Resolve signed centroid drift relative to the integral of reported rise speed."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_late_windows import observe
from scripts.verify_hysing_featflow import records


def trajectory(time, centroid, speed, edges):
    def displacement(start, stop):
        duration = stop-start
        v = observe(time, centroid, speed, duration, end=stop)
        height = 1000.*duration*v['centroid_speed_m_s']
        integrated = 1000.*duration*v['gas_speed_m_s']
        return dict(centroid_displacement_mm=height, integrated_speed_mm=integrated,
                    centroid_minus_integral_mm=height-integrated)
    windows = [displacement(lo,hi) for lo,hi in zip(edges,edges[1:])]
    total = displacement(edges[0],edges[-1])
    for key in total:
        if not math.isclose(sum(row[key] for row in windows), total[key], abs_tol=1e-9):
            raise ArithmeticError("window displacements do not recover the independent full interval")
    return dict(windows=windows,total=total)


def measure(reference, paths):
    # Use the published comparison start, covered by all three data sets.
    edges = [.01, .75, 1.5, 2.25, 3.]
    refs, hashes = {}, {}
    for group, table, _, digest in records(reference,2):
        if table[0,0] > edges[0]:
            raise ValueError("reference does not cover the comparison start")
        refs[group] = trajectory(table[:,0],table[:,3],table[:,4],edges)
        hashes[group] = digest
    runs = []
    for path in paths:
        h = json.loads(path.read_bytes())
        if h['case'] != 2 or h['files_sha256'] != hashes or h.get('mirrored_half'):
            raise ValueError("expected a full-tank trajectory with matching Case 2 reference hashes")
        obs = h['observations']
        run = trajectory(np.asarray(h['time_s']),[v['centroid_y_m'] for v in obs],
                         [v['rise_velocity_m_s'] for v in obs],edges)
        runs.append(dict(cells=h['cpd'],method=h.get('transport_reconstruction','youngs'),**run))
    return dict(edges_s=edges, reference_hashes=hashes, references=refs,runs=runs)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('histories',type=Path,nargs='+')
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=measure(args.reference,args.histories)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
