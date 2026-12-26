"""Compare repeated phase fitting with transport of the previous material slip."""
import argparse
import json
from pathlib import Path

from verify_dual_moving_contact import run


def measure():
    rows = []
    for cells in (24, 48):
        for angle in (31, 57):
            for component in (0, 1):
                for affine in (False, True):
                    row = dict(cells=cells, angle_deg=angle, component=component, affine=affine)
                    for key, carry in (("refitted", False), ("advected", True)):
                        trial = run(cells, angle, 1000, component, affine, carry_slip=carry)
                        row[key] = trial["methods"]["material"]
                        row["gas_balance_residual"] = trial["max_gas_balance_residual"]
                    rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against and rows != json.loads(args.check_against.read_text()):
        parser.exit(1, "Moving-material measurements differ from the archive.\n")
    print(json.dumps(rows, indent=2, allow_nan=False))
