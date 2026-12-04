"""Check minority gas crossing a uniform face against the exact rectangular strip area."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.vof_plic import advect_plic


def measure():
    rows = []
    for exponent in (8, 24, 32, 48):
        gas_fraction = 2.0 ** -exponent
        sheet = torch.zeros((8, 8), dtype=torch.float64)
        sheet[:3] = 1.
        sheet[3] = 1. - gas_fraction
        for axis in ("x", "y"):
            alpha = sheet if axis == "x" else sheet.T.contiguous()
            for courant in (.1, 1e-6, 1e-12, 2.0**-56):
                for sign in (-1., 1.):
                    expected = sign * courant * gas_fraction
                    results = {}
                    for method in ("complement", "direct"):
                        u = alpha.new_zeros((8, 9))
                        v = alpha.new_zeros((9, 8))
                        (u if axis == "x" else v).fill_(sign * courant)
                        ledger = {}
                        out = advect_plic(alpha, u, v, 1., 1., 1., conservative_bounds=True,
                                          split_compression=True, complementary_split_flux=True,
                                          direct_phase_flux=method == "direct", flux_ledger=ledger)
                        if not torch.equal(out, alpha):
                            raise ArithmeticError("uniform tangential translation changed the plane")
                        face = ledger["gas_flux_" + axis]
                        value = (face[3, 4] if axis == "x" else face[4, 3]).item()
                        results[method] = value
                    rows.append(dict(gas_fraction=gas_fraction, axis=axis, courant=sign*courant,
                                     analytical_gas_flux=expected, **results))
                    if abs(results["direct"] - expected) > 1e-11 * abs(expected):
                        raise ArithmeticError(f"minority flux differs from its analytical strip: {rows[-1]}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against:
        expected = json.loads(args.check_against.read_bytes())
        compare(rows, expected)
        for row, ref in zip(rows, expected, strict=True):
            for key in ("analytical_gas_flux", "complement", "direct"):
                if not math.isclose(row[key], ref[key], rel_tol=1e-12, abs_tol=0.):
                    raise ArithmeticError(f"thin-phase flux regression differs for {key}")
    print(json.dumps(rows, indent=2, allow_nan=False))
