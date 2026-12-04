"""Measure wallward and inward displacement within the Hysing Case 2 skirt."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.hysing_vertical_transport import vertical_transport_distance
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.vof_plic import cut_area, reconstruct

BOTTOM, TOP = 9/16, 10/16


def strip_areas(alpha, h, subdivisions):
    """Cut the terminal Youngs planes into vertical strips inside the fixed band."""
    normal, cut = reconstruct(alpha, plane_tolerance=0.)
    band = slice(round(BOTTOM/h), round(TOP/h))
    ax, ay = normal[band].unbind(-1)
    step = ax[..., None] / subdivisions
    liquid = cut_area(step, ay[..., None], cut[band, ..., None] -
                      step*torch.arange(subdivisions, device=alpha.device))
    parent = alpha[band, ..., None]
    liquid = torch.where((parent == 0) | (parent == 1), parent, liquid)
    if (liquid.mean(-1)-alpha[band]).abs().max() > 1e-12:
        raise ArithmeticError("subdivision changed a parent cell volume")
    return (1-liquid).sum(0).flatten().numpy()*h*h/subdivisions


def displacement(gas, reference, width):
    """Compare x and distance to the tank centreline after normalizing each area."""
    middle = len(gas)//2
    def fold(mass):
        return mass[:middle][::-1]+mass[middle:]
    result = dict(gas_m2=float(gas.sum()), reference_m2=float(reference.sum()),
                  gas_left_m2=float(gas[:middle].sum()), reference_left_m2=float(reference[:middle].sum()))
    # Below the archived geometric closure tolerance, normalization amplifies roundoff.
    if min(result['gas_m2'], result['reference_m2']) <= 1e-12:
        return dict(**result, horizontal_w1_m=None, radial_w1_m=None, toward_wall_m=None,
                    toward_center_m=None, reference_minus_solver_radius_m=None)
    signed = vertical_transport_distance(gas, reference, width)
    radial = vertical_transport_distance(fold(gas), fold(reference), width)
    if radial['wasserstein_m'] > signed['wasserstein_m']+1e-12:
        raise ArithmeticError("folding increased the transport distance")
    return dict(**result, horizontal_w1_m=signed['wasserstein_m'], radial_w1_m=radial['wasserstein_m'],
                toward_wall_m=radial['upward_m'], toward_center_m=radial['downward_m'],
                reference_minus_solver_radius_m=radial['reference_minus_numerical_centroid_m'])


def measure(directory, archive, *, resolved_curvature_weights=False):
    groups = list(records(directory, 2))
    rows = []
    if resolved_curvature_weights:
        fields = [
            (16, 'rt0_capillary', variant, archive/f'{prefix}_skirt_field_16.json',
             archive/f'{prefix}_skirt_placement_16.json')
            for variant, prefix in [('fraction_weight', 'case2_resolved_youngs'),
                                    ('length_weight', 'case2_curvature_length')]
        ]
    else:
        fields = [
            (n, model, None, archive/f'{model}_vertical_field_{n}.json',
             archive/f'{model}_vertical_profile_{n}.json')
            for n in (16, 24) for model in ('rt0_capillary', 'rt0_subcells2')
        ]
    for n, model, variant, path, profile_path in fields:
        h = .5/n
        raw = path.read_bytes()
        field = json.loads(raw)
        alpha = torch.tensor(field['liquid_fraction'], dtype=torch.float64)
        if (field['cells'], field['spacing_m'], field['time_s'], field['model'], alpha.shape) != (
                n, h, 3., model, (4*n, 2*n)):
            raise ValueError(f"unexpected archived field in {path}")
        band = slice(round(BOTTOM/h), round(TOP/h))
        profile = json.loads(profile_path.read_bytes())
        for r in (1, 4, 16):
            gas = strip_areas(alpha, h, r)
            for group, _, traces, hashes in groups:
                fractions = cell_fractions(traces, 2*n*r, 4*n, h/r, h)
                reference = fractions[band].sum(0).numpy()*h*h/r
                expected = profile['groups'][group]['raw']['height_profile'][9]
                if (expected['bottom_m'], expected['top_m']) != (BOTTOM, TOP):
                    raise ValueError("unexpected height profile")
                for mass, key in ((gas, 'excess_m2'), (reference, 'missing_m2')):
                    if abs(mass.sum()-expected['common_m2']-expected[key]) > 1e-12:
                        raise ArithmeticError("strip areas disagree with archived polygon overlaps")
                rows.append(dict(**({'variant': variant} if variant else {}), model=model, cells=n, strips_per_cell=r, group=group,
                                 field_sha256=hashlib.sha256(raw).hexdigest(), reference_sha256=hashes,
                                 **displacement(gas, reference, h/r)))
    return dict(time_s=3., bottom_m=BOTTOM, top_m=TOP, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--check-against', type=Path)
    parser.add_argument('--resolved-curvature-weights', action='store_true',
                        help='compare fraction and length donor weights on the resolved 16-cell grid')
    args = parser.parse_args()
    result = measure(args.directory, args.archive, resolved_curvature_weights=args.resolved_curvature_weights)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
