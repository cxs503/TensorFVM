"""Close radial and vertical gas budgets within the 9/16–10/16 m Hysing skirt band."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_reference_grid import cell_fractions
from scripts.verify_hysing_skirt_radius import BOTTOM, TOP
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def fold_areas(columns):
    """Group columns into eight equal-width shells centred on x=0.5 m."""
    left, right = np.split(columns, 2)
    return (left[::-1]+right).reshape(8, -1).sum(axis=1)


def shell_fluxes(ledger, lower, upper, n):
    """Positive radial face flux points away from the tank centre on either side."""
    x = ledger['gas_flux_x'][lower:upper].sum(dim=0).numpy()
    offsets = np.arange(9)*(n//8)
    radial = x[n+offsets]-x[n-offsets]
    y = ledger['gas_flux_y']
    vertical = fold_areas((y[lower]-y[upper]).numpy())
    source = fold_areas((ledger['gas_compression'][lower:upper]+
                         ledger['gas_bounds_change'][lower:upper]).sum(dim=0).numpy())
    return radial, vertical, source


def measure(reference, archive, model, n):
    if n not in (16,24) or model not in ('rt0_capillary','rt0_subcells2'):
        raise ValueError("expected one of the four archived skirt fields")
    history = json.loads((archive/f'{model}_history_{n}.json').read_bytes())
    field = json.loads((archive/f'{model}_vertical_field_{n}.json').read_bytes())
    s = make_hysing_rt0_solver(2, n, formulation=model)
    h = s.dx
    lower, upper = round(BOTTOM/h), round(TOP/h)
    def inventory():
        return h*h*fold_areas((1.-s.alpha[lower:upper]).sum(dim=0).numpy())
    initial = inventory()
    times = history['time_s']
    start = 0
    windows = []
    rad, vert, src = np.zeros(9), np.zeros(8), np.zeros(8)
    for step, end in enumerate(times[1:], start=1):
        s.step(min(s.stable_time_step(), 3.-s.time))
        if s.time != end:
            raise ArithmeticError(f'accepted clock differs at step {step}')
        r, v, c = shell_fluxes(s.plic_flux_ledger, lower, upper, n)
        rad += r*h*h
        vert += v*h*h
        src += c*h*h
        if end < .25*(len(windows)+1):
            continue
        final = inventory()
        residual = final-initial+np.diff(rad)-vert-src
        if np.abs(residual).max()>1e-12 or max(abs(rad[0]),abs(rad[-1]))>1e-12:
            raise ArithmeticError("shell budget or impermeable outer boundary failed")
        windows.append(dict(start_s=times[start], end_s=end, steps=step-start, initial_m2=initial.tolist(),
                            final_m2=final.tolist(), outward_face_m2=rad.tolist(), vertical_net_in_m2=vert.tolist(),
                            compression_and_bounds_m2=src.tolist(), residual_m2=residual.tolist()))
        start, initial = step, final
        for vec in (rad, vert, src):
            vec.fill(0.)
    if len(windows)!=12 or s.time!=3. or not np.array_equal(s.alpha.numpy(),field['liquid_fraction']):
        raise ArithmeticError("terminal field or observation window differs from archive")
    groups={}
    for name, _, lines, hashes in records(reference, 2):
        if hashes != history['files_sha256'][name]:
            raise ValueError("reference input changed")
        areas=h*h*fold_areas(cell_fractions(lines,2*n,4*n,h,h)[lower:upper].sum(dim=0).numpy())
        groups[name]=dict(reference_sha256=hashes, area_m2=areas.tolist(), solver_minus_reference_m2=(final-areas).tolist())
    return dict(model=model, cells_per_diameter=n, height_band_m=[BOTTOM,TOP],
                radial_faces_m=(np.arange(9)/16).tolist(), windows=windows, reference=groups)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('--model',choices=('rt0_capillary','rt0_subcells2'),required=True)
    p.add_argument('--cells',type=int,choices=(16,24),required=True)
    p.add_argument('--check-against',type=Path)
    a=p.parse_args()
    result=measure(a.reference,a.archive,a.model,a.cells)
    if a.check_against:
        compare(result,json.loads(a.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
