"""Compare exact band area and mean radius for resolved-curvature cases at two resolutions."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_reference_grid import polygon_cell_moments
from scripts.verify_hysing_skirt_radius_moments import radius_in_band
from tensorfvm.vof_plic import reconstruct_gas_moments


def measure(directory, archive):
    first = json.loads((archive/'case2_exact_skirt_radius_16.json').read_bytes())
    refs = list(records(directory, 2))
    result = []
    for mode, variant in [('resolved','fraction_weight'), ('length','length_weight')]:
        field = json.loads((archive/f'case2_curvature_{mode}_history_24.json').read_bytes())
        if (field['case'], field['cpd'], field['curvature'], field['time_s'][-1]) != (
                2, 24, f'height_circular_{mode}_extension', 3.):
            raise ValueError("unexpected Case 2 configuration")
        h = .5/24
        alpha = torch.tensor(field['terminal_liquid_fraction'], dtype=torch.float64)
        if alpha.shape != (96,48) or not torch.isfinite(alpha).all() or alpha.min()<0 or alpha.max()>1:
            raise ValueError("invalid terminal liquid fractions")
        area, radius = radius_in_band(1.-alpha, reconstruct_gas_moments(alpha), h)
        for group, _, traces, hashes in refs:
            if hashes != field['files_sha256'][group]:
                raise ValueError("changed reference")
            gas, moments = polygon_cell_moments(traces, 48, 96, h, h)
            ref_area, ref_radius = radius_in_band(gas, moments, h)
            control, = [r for r in first if r['group']==group and r['variant']==variant]
            if (abs(ref_area-control['reference_area_m2']) > 1e-12
                    or (ref_radius is None) != (control['reference_radius_m'] is None)
                    or (ref_radius is not None and abs(ref_radius-control['reference_radius_m']) > 1e-12)):
                raise ArithmeticError("independent reference integral changed with the integration mesh")
            difference = None if radius is None or ref_radius is None else ref_radius-radius
            result.append(dict(variant=variant, group=group, reference_area_m2=ref_area,
                               radius_error_16_m=control['reference_minus_solver_radius_m'],
                               radius_error_24_m=difference, area_error_16_m2=control['solver_area_m2']-ref_area,
                               area_error_24_m2=area-ref_area))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    result = measure(args.reference,args.archive)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
