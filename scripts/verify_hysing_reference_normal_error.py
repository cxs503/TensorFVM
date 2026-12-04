"""Reconstruct each group's exact Hysing cell inventories and measure error against its own contour."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_geometric_overlap import common_with_reference
from scripts.verify_hysing_reference_grid import cell_fractions, SKIRT_CUT_M


def measure(reference):
    rows = []
    hashes = {}
    for group, _, traces, digest in records(reference, 2):
        hashes[group] = digest
        coarse = None
        for n in (16, 32, 64):
            h = .5/n
            target = cell_fractions(traces, 2*n, 4*n, h, h)
            if coarse is not None:
                averaged = target.reshape(2*n, 2, n, 2).mean((1, 3))
                torch.testing.assert_close(averaged, coarse, rtol=0., atol=2.e-12)
            coarse = target
            alpha = 1. - target
            cut = round(SKIRT_CUT_M/h)
            for method in ("youngs", "elvira", "elvira_l1"):
                common = common_with_reference(alpha, h, h, traces, method)
                if torch.any(common < (target+target-1.).clamp_min(0.) - 1.e-11) or torch.any(common > target+1.e-11):
                    raise ArithmeticError("reconstructed overlap violates cell inventory bounds")
                # Both the input polygon and its reconstruction occupy the
                # same area in every cell. The missing and excess are equal.
                error = 2.*(target-common)*h*h*1.e4
                rows.append(dict(reference=group, cells_per_diameter=n, reconstruction=method,
                                 skirt_reference_cm2=target[:cut].sum().item()*h*h*1.e4,
                                 skirt_difference_cm2=error[:cut].sum().item(),
                                 full_difference_cm2=error.sum().item()))
    return dict(reference_hashes=hashes, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("--check-against",type=Path)
    args = parser.parse_args()
    result = measure(args.reference)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
