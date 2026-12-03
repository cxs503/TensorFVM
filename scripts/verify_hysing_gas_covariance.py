"""Compare whole-bubble second moments with native Hysing gas outlines."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.verification.bubble_rise import plic_phase_covariance
if __package__:
    from .check_hysing_centroid_feedback import ARCHIVE, compare
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_native_moment_flux import terminal_solver
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from check_hysing_centroid_feedback import ARCHIVE, compare
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_native_moment_flux import terminal_solver
    from verify_hysing_reference_grid import polygon_cell_moments


def polygon_distribution(rings):
    """Integrate all disjoint gas components by signed triangles."""
    area = 0.
    first, second = np.zeros(2), np.zeros((2, 2))
    origin = np.asarray(rings[0][0])
    components = []
    for ring in rings:
        a = np.asarray(ring) - origin
        b = np.roll(a, -1, axis=0)
        weight = .5*(a[:, 0]*b[:, 1]-b[:, 0]*a[:, 1])
        weight *= np.sign(weight.sum())
        ring_area = weight.sum()
        ring_first = weight @ (a+b)/3.
        area += ring_area
        first += ring_first
        components.append((ring_area, ring_first/ring_area))
        for pair in (a+b, a, b):
            second += pair.T @ (weight[:, None]*pair)/12.
    centre = first/area
    covariance = second/area - np.outer(centre, centre)
    between = sum(w*np.outer(c-centre, c-centre) for w,c in components)/area
    return covariance, between


def measures(cov):
    return dict(covariance_m2=cov.tolist(), horizontal_vertical_aspect=float(np.sqrt(cov[0,0]/cov[1,1])))


def observe(directory, solver):
    dx, dy = solver.dx, solver.dy
    simulated = measures(plic_phase_covariance(1.-solver.alpha, dx, dy).numpy())
    groups = {}
    for name, _, rings, hashes in records(directory, 2):
        cov, between = polygon_distribution(rings)
        native = measures(cov)
        native["component_count"] = len(rings)
        native["between_component_covariance_m2"] = between.tolist()
        native["vertical_variance_between_fraction"] = float(between[1,1]/cov[1,1])
        f, _ = polygon_cell_moments(rings, solver.nx, solver.ny, dx, dy)
        raster = measures(plic_phase_covariance(f, dx, dy).numpy())
        aspect = native["horizontal_vertical_aspect"]
        groups[name] = dict(files_sha256=hashes, native=native, raster_plic=raster,
                            raster_relative_error=raster["horizontal_vertical_aspect"]/aspect-1.,
                            simulated_relative_error=simulated["horizontal_vertical_aspect"]/aspect-1.)
    return dict(cpd=solver.nx//2, time_s=solver.time, source=SOURCE, simulated=simulated, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, choices=(16, 32, 64), required=True)
    parser.add_argument("--check-archive", action="store_true")
    args = parser.parse_args()
    row = observe(args.directory, terminal_solver(args.cpd))
    if args.check_archive:
        archive = json.loads(ARCHIVE.with_name("terminal_gas_covariance.json").read_text())
        compare(row, next(r for r in archive if r["cpd"] == args.cpd))
    print(json.dumps(row, indent=2, allow_nan=False))
