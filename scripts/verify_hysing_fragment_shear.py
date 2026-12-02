"""Stretch digitized Case 2 gas with a linear vertical shear, then reverse the flow."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfvm.vof_plic import advect_plic, shear_periodic_moments
from tensorfvm.twophase_gap.hysing_gate import gas_inventory_below

if __package__:
    from .verify_hysing_featflow import records as featflow_records, SOURCE
    from .verify_hysing_fragment_translation import compare
    from .verify_hysing_reference_grid import SKIRT_CUT_M, cell_fractions, polygon_cell_moments, reference_traces
else:
    from verify_hysing_featflow import records as featflow_records, SOURCE
    from verify_hysing_fragment_translation import compare
    from verify_hysing_reference_grid import SKIRT_CUT_M, cell_fractions, polygon_cell_moments, reference_traces


def run(traces, n, rate, reconstruction, *, half_face_velocities=False, linear_face_flux=False, moment_transport=False):
    h = .5/n
    nx, ny = 2*n, 4*n
    # During the first second x is constant and y increases by rate*(x-.5).
    # Affine shear maps each polygon edge to another straight segment.
    deformed = [[(x, y+rate*(x-.5)) for x, y in trace] for trace in traces]
    if any(not 0. < y < 2. for trace in deformed for _, y in trace):
        raise ValueError("the prescribed shear takes a reference trace out of the box")
    initial = 1.-cell_fractions(traces, nx, ny, h, h)
    stretched = 1.-cell_fractions(deformed, nx, ny, h, h)
    alpha = initial.clone()
    x = (torch.arange(nx, dtype=alpha.dtype)+.5)*h
    v = (rate*(x-.5)).expand(ny+1, nx)
    u = alpha.new_zeros((ny, nx+1))
    steps = max(1, math.ceil(float(v.abs().max())/(.4*h)))
    if half_face_velocities or linear_face_flux:
        offset = .5 if linear_face_flux else .25
        v = v[..., None] + v.new_tensor((-offset, offset))*rate*h
        u = u[..., None].expand(-1, -1, 2)
    if moment_transport:
        phase,moments = polygon_cell_moments(traces,nx,ny,h,h)
        edge_steps = rate*(torch.arange(nx+1,dtype=alpha.dtype)*h-.5)/(steps*h)
    result = {}
    for label, sign, exact in (("stretched", 1., stretched), ("returned", -1., initial)):
        for _ in range(steps):
            if moment_transport:
                phase,moments = shear_periodic_moments(phase,moments,sign*edge_steps,axis=0)
                alpha = 1.-phase
                continue
            alpha = advect_plic(alpha, u, sign*v, 1./steps, h, h, conservative_bounds=True,
                                split_compression=True, reconstruction=reconstruction,
                                half_face_velocities=half_face_velocities, linear_face_flux=linear_face_flux)
        result[label] = compare(alpha, exact, h, SKIRT_CUT_M)
        result[label]["exact_skirt_m2"] = gas_inventory_below(exact, h, h, SKIRT_CUT_M)["gas_below_cut_m2"]
    return dict(cells_per_diameter=n, strain=rate, steps_per_leg=steps, reconstruction=reconstruction, moment_transport=moment_transport,
                half_face_velocities=half_face_velocities, linear_face_flux=linear_face_flux, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--featflow", action="store_true", help="use the three original Case 2 polygons")
    parser.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64])
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--moment-transport", action="store_true",
                      help="transport native area and vector moments with the affine shear map")
    speed.add_argument("--linear-face-flux", action="store_true", help="integrate the affine shear over each face")
    speed.add_argument("--half-face-velocities", action="store_true", help="evaluate shear at the two half-face centroids")
    args = parser.parse_args()
    if any(n < 8 or n % 8 for n in args.cpd):
        parser.error("use positive multiples of eight for the cut-aligned meshes")
    records = {}
    sources = ((group, {"source": SOURCE, "files_sha256": hashes}, traces)
               for group, _, traces, hashes in featflow_records(args.directory, 2)) if args.featflow else reference_traces(args.directory)
    for group, ref, traces in sources:
        records[group] = dict(source=ref["source"],
                              runs=[run(traces, n, 1.5, method, half_face_velocities=args.half_face_velocities, linear_face_flux=args.linear_face_flux, moment_transport=args.moment_transport) for n in args.cpd for method in (("moments",) if args.moment_transport else ("youngs","elvira"))])
        if args.featflow:
            records[group]["files_sha256"] = ref["files_sha256"]
    print(json.dumps(records, indent=2, allow_nan=False))
