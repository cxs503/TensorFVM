"""Compare reconstructed shared face apertures directly with the original Hysing polygons."""
import argparse
import json
from pathlib import Path

import numpy as np
from tensorfvm.vof_plic import reconstruct, shared_gas_apertures

if __package__:
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_plic_components import inventory_from_faces
    from .verify_hysing_reference_grid import cell_fractions, polygon_face_apertures
else:
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_plic_components import inventory_from_faces
    from verify_hysing_reference_grid import cell_fractions, polygon_face_apertures


def run(directory, n):
    h = .5/n
    groups = {}
    floor = 1.e-8
    for name, _, traces, hashes in records(directory,2):
        gas = cell_fractions(traces,2*n,4*n,h,h)
        alpha = 1.-gas
        exact = polygon_face_apertures(traces,2*n,4*n,h,h)
        source = np.concatenate([a.ravel() for a in exact])
        budget = inventory_from_faces(gas.numpy(),h,*exact,(floor,))[0]
        methods = {}
        for method in ("youngs","elvira","lvira"):
            normal, cut = reconstruct(alpha,method=method,plane_tolerance=0.)
            apertures = [a.numpy() for a in shared_gas_apertures(alpha,normal,cut)]
            measured = np.concatenate([a.ravel() for a in apertures])
            diff = measured-source
            methods[method] = dict(false_closed_faces=int(np.sum((source>floor)&(measured<=floor))),
                                   false_open_faces=int(np.sum((source<=floor)&(measured>floor))),
                                   missing_open_length_m=float(np.maximum(-diff,0.).sum()*h),
                                   excess_open_length_m=float(np.maximum(diff,0.).sum()*h),
                                   max_face_error=float(np.max(np.abs(diff))),
                                   inventory=inventory_from_faces(gas.numpy(),h,*apertures,(floor,))[0])
        groups[name] = dict(native_contours=len(traces),files_sha256=hashes,polygon_inventory=budget,
                            native_open_faces=int((source>floor).sum()),methods=methods)
    return dict(cpd=n,contact_floor=floor,source=SOURCE,groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32,64,128])
    args = parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n) for n in args.cpd],indent=2,allow_nan=False))
