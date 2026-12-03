"""Check projected first moments of three original Hysing Case 2 outlines."""
import argparse
import json
from pathlib import Path

import torch

from tensorfvm.vof_plic import band_plane_constants, centroid_band_normal, cut_centered_moments, moment_aligned_normal
if __package__:
    from .verify_hysing_featflow import SOURCE, records
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import SOURCE, records
    from verify_hysing_reference_grid import polygon_cell_moments


def run(directory, cpd):
    h = .5/cpd
    groups = {}
    for name, _, traces, hashes in records(directory, 2):
        f, m = polygon_cell_moments(traces, 2*cpd, 4*cpd, h, h)
        backup = f.new_tensor([1., 0.]).expand_as(m)
        aligned = moment_aligned_normal(f, m, backup)
        direction, _ = centroid_band_normal(f, m, aligned)
        projected = (m*direction).sum(-1)
        minimum = (cut_centered_moments(f, direction)*direction).sum(-1)
        excess = (projected.abs()+minimum).clamp_min(0.)
        # Exercise the actual band fit with its standard admissibility checks.
        band_plane_constants(f, direction, projected)
        pure = (f==0.) | (f==1.)
        groups[name] = dict(files_sha256=hashes, area_m2=float(f.sum())*h*h,
                            max_pure_cell_moment=float(m[pure].abs().max()),
                            max_projection_excess=float(excess.max()),
                            cells_outside_tolerance=int((excess>32*torch.finfo(f.dtype).eps).sum()))
    return dict(source=SOURCE, cells_per_diameter=cpd, dx_m=h, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, default=64)
    args = parser.parse_args()
    if args.cpd < 1:
        parser.error("cells per diameter must be positive")
    print(json.dumps(run(args.directory, args.cpd), indent=2, allow_nan=False))
