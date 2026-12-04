"""Test a three-grid power-law prediction against a held-out Hysing Case 2 grid."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from scripts.compare_hysing_peak_sampling import knots
from scripts.verify_hysing_featflow import SOURCE, records


def predict(cells, training):
    """Fit Q(n)=limit+B/n**p for p>0 using only the first three observations."""
    n1,n2,n3,n4 = cells
    if not 0 < n1 < n2 < n3 < n4 or not np.isfinite(training).all():
        raise ValueError("need ordered positive resolutions and finite observations")
    a,b,c = math.log(n2/n1),math.log(n3/n2),math.log(n4/n3)
    first, second = np.diff(training)
    if first == 0 or second == 0 or np.sign(first) != np.sign(second):
        return dict(status="stationary or sign change")
    log_ratio = math.log(abs(first))-math.log(abs(second))
    if log_ratio <= math.log(a/b) + 1e-14:
        return dict(status="no positive order")
    def equation(p):
        if p == 0:
            return math.log(a/b)-log_ratio
        return p*a + math.log(-math.expm1(-p*a)) - math.log(-math.expm1(-p*b)) - log_ratio
    hi = 1.
    while equation(hi) < 0:
        hi *= 2
    order = brentq(equation,0.,hi,xtol=1e-14)
    correction = second * math.exp(-order*b)*(-math.expm1(-order*c))/(-math.expm1(-order*b))
    return dict(status="fitted", order=order, prediction=float(training[-1]+correction))


def mean(t, v, start, stop):
    points = knots(t, start, stop)
    samples = np.interp(points,t,v)
    return float(np.dot(np.diff(points),samples[1:]+samples[:-1])/(2*(stop-start)))


def measure(directory, archive):
    files = ("rt0_capillary_resolved_face_history_16", "case2_curvature_resolved_history_24",
             "case2_transport_youngs_history_32", "case2_transport_youngs_history_48")
    cells = (16,24,32,48)
    external = list(records(directory,2))
    digests = {k:d for k,_,_,d in external}
    histories = []
    hashes = {}
    for n, name in zip(cells,files,strict=True):
        path = archive/(name+".json")
        raw = path.read_bytes()
        run = json.loads(raw)
        if (run["case"] != 2 or run["cpd"] != n or run["model"] != "rt0_capillary"
                or run["curvature"] != "height_circular_resolved_extension" or run["files_sha256"] != digests
                or run.get("transport_reconstruction", "youngs") != "youngs" or run.get("mirrored_half")
                or run["pressure_link_width"] is not None):
            raise ValueError("need matched full-tank RT0 Youngs histories")
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        histories.append(run)
    rows = []
    for start,stop in ((.0125,1.5),(1.5,3.),(.0125,3.)):
        for key, label, col, scale in (("rise_velocity_m_s","speed_mm_s",4,1000.),
                                      ("centroid_y_m","height_mm",3,1000.),("circularity","circularity",2,1.)):
            values = [scale*mean(np.asarray(h["time_s"]),[r[key] for r in h["observations"]],start,stop)
                      for h in histories]
            fit = predict(cells,values[:3])
            if fit["status"] == "fitted":
                fit["prediction_minus_48"] = fit["prediction"]-values[3]
            refs = {k:scale*mean(table[:,0],table[:,col],start,stop) for k,table,_,_ in external}
            rows.append(dict(window_s=[start,stop],observable=label,values=values,fit=fit,
                             grid32_minus_48=values[2]-values[3],independent_means=refs))
    return dict(reference_source=SOURCE,reference_hashes=digests,histories_sha256=hashes,cells=cells,rows=rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references",type=Path)
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    print(json.dumps(measure(args.references,args.archive),indent=2,allow_nan=False))
