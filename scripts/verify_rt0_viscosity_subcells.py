"""Measure inclined-layer traction residuals at fixed stress-grid resolution."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_planar_stress import layer


def measure():
    rows = []
    for n in (16,32):
        for angle in (0.,30.,45.):
            for ratio in (1.,100.,.01):
                for parent in (1,2):
                    row = layer(n,angle,.375,ratio,False,viscosity_parent_ratio=parent)
                    row["viscosity_parent_ratio"] = parent
                    rows.append(row)
    return dict(traction_pa=1.,domain_m=[1.,1.],rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    args = parser.parse_args()
    result = measure()
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
