"""Locate lateral deficits in the physical Case 2 strip at 0.625–0.6875 m."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_reference_grid import cell_fractions


def measure(reference, band_file):
    bands = json.loads(band_file.read_bytes())
    band = 10
    if bands["height_edges_m"][band:band+2] != [.625, .6875]:
        raise ValueError("unexpected physical height band")
    outlines = {}
    for group, _, traces, hashes in records(reference, 2):
        if hashes != bands["reference_hashes"][group]:
            raise ValueError("reference files differ from band benchmark")
        ref = cell_fractions(traces, 8, 32, 1/8, 1/16)[band].numpy()*1e4/128
        finer = cell_fractions(traces, 16, 64, 1/16, 1/32)
        combined = finer[2*band:2*band+2].reshape(2,8,2).sum(dim=(0,2)).numpy()*1e4/512
        np.testing.assert_allclose(ref, combined, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(ref.sum(), bands["reference_area_cm2"][group][band], atol=1e-8, rtol=0.)
        outlines[group] = ref
    low, high = np.min(list(outlines.values()),axis=0), np.max(list(outlines.values()),axis=0)
    rows = []
    for previous in bands["runs"]:
        n = previous["cells"]
        field = json.loads((band_file.parent/previous["source"]).read_bytes())
        gas = 1-np.asarray(field.get("liquid_fraction", field.get("terminal_liquid_fraction")))
        if gas.shape != (4*n,2*n) or n % 8 or not np.all((gas>=0)&(gas<=1)):
            raise ValueError("expected a bounded field aligned with physical strip boundaries")
        stride = n//8
        area = gas[band*stride:(band+1)*stride].reshape(stride,8,n//4).sum(axis=(0,2))*(.5/n)**2*1e4
        np.testing.assert_allclose(area.sum(), previous["gas_cm2"][band], atol=1e-10, rtol=0.)
        signed = area - np.clip(area,low,high)
        distances = {k:float(np.abs(area-value).sum()) for k,value in outlines.items()}
        outside = float(np.abs(signed).sum())
        if outside > min(distances.values()) + 1e-10:
            raise ArithmeticError("distance to the reference intervals exceeds a reference distance")
        rows.append(dict(cells=n, transport=previous["transport"], gas_cm2=area.tolist(),
                         signed_outside_cm2=signed.tolist(), excess_cm2=float(np.maximum(signed,0.).sum()),
                         deficit_cm2=float(np.maximum(-signed,0.).sum()), reference_l1_cm2=distances))
    return dict(x_edges_m=(np.arange(9)/8).tolist(), height_m=[.625,.6875],
                reference_cm2={k:v.tolist() for k,v in outlines.items()},
                reference_hashes=bands["reference_hashes"],runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("band_file",type=Path)
    parser.add_argument("--check-against",type=Path)
    args = parser.parse_args()
    output = measure(args.reference,args.band_file)
    if args.check_against:
        compare(output,json.loads(args.check_against.read_bytes()))
    print(json.dumps(output,indent=2,allow_nan=False))
