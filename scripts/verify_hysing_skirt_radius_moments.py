"""Integrate the mean distance from the centreline exactly on each clipped gas polygon."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_reference_grid import polygon_cell_moments
from scripts.verify_hysing_skirt_radius import BOTTOM, TOP
from tensorfvm.vof_plic import reconstruct_gas_moments


def radius_in_band(gas, moments, h):
    """Use centred dimensionless first moments; the centreline must be a cell face."""
    if gas.shape[1] % 2 or moments.shape != (*gas.shape, 2):
        raise ValueError("expected a face-aligned centreline and centred gas moments")
    lower, upper = BOTTOM/h, TOP/h
    if not lower.is_integer() or not upper.is_integer():
        raise ValueError("band edges must be grid faces")
    band = slice(int(lower), int(upper))
    radius = (torch.arange(gas.shape[1], dtype=gas.dtype, device=gas.device)
              + .5 - gas.shape[1]/2)*h
    volume = gas[band].sum()
    area = float(volume)*h*h
    if area <= 1e-12:
        return area, None
    integral = gas[band]*radius.abs() + h*moments[band, :, 0]*radius.sign()
    return area, float(integral.sum()/volume)


def measure(directory, archive):
    sampled = json.loads((archive/'case2_curvature_weights_radial_16.json').read_bytes())['rows']
    n = 16
    h = .5/n
    refs = {}
    for name, _, traces, hashes in records(directory, 2):
        gas, moments = polygon_cell_moments(traces, 2*n, 4*n, h, h)
        refs[name] = (*radius_in_band(gas, moments, h), hashes)
    rows = []
    for variant, prefix in [('fraction_weight', 'case2_resolved_youngs'), ('length_weight', 'case2_curvature_length')]:
        field = json.loads((archive/f'{prefix}_skirt_field_16.json').read_bytes())
        if (field['cells'], field['time_s'], field['spacing_m']) != (n, 3., h):
            raise ValueError("unexpected terminal field")
        liquid = torch.tensor(field['liquid_fraction'], dtype=torch.float64)
        area, radius = radius_in_band(1-liquid, reconstruct_gas_moments(liquid), h)
        for group, (reference_area, reference_radius, hashes) in refs.items():
            exact = reference_radius - radius if reference_radius is not None and radius is not None else None
            errors = []
            for sample in sampled:
                if (sample['variant'],sample['group']) != (variant,group):
                    continue
                if (sample['reference_sha256'] != hashes or abs(area-sample['gas_m2']) > 1e-12
                        or abs(reference_area-sample['reference_m2']) > 1e-12):
                    raise ValueError("polygon area or reference differs from strip benchmark")
                strip = sample['reference_minus_solver_radius_m']
                if (strip is None) != (exact is None):
                    raise ValueError("inconsistent empty-band handling")
                errors.append(dict(strips_per_cell=sample['strips_per_cell'],
                                   strip_minus_exact_m=None if exact is None else strip-exact))
            if [r['strips_per_cell'] for r in errors] != [1,4,16]:
                raise ValueError("incomplete strip refinement")
            rows.append(dict(variant=variant, group=group, solver_area_m2=area, reference_area_m2=reference_area,
                             solver_radius_m=radius, reference_radius_m=reference_radius,
                             reference_minus_solver_radius_m=exact, strip_errors=errors))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('archive', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = measure(args.directory, args.archive)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
