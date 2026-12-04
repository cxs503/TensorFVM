"""Compare normal reconstruction at the parent and child levels on constant-traction layers."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_planar_stress import layer


def measure():
    rows = []
    for n in (32,64):
        for angle in (0.,15.,30.,45.):
            for ratio in (.01,1.,100.):
                for geometry in ("elvira","youngs"):
                    for inherit in (False,True):
                        obs = layer(n,angle,.375,ratio,True,pressure_geometry=geometry,inherit_geometry=inherit)
                        rows.append(dict(pressure_geometry=geometry,inherited_normals=inherit,**obs))
    return dict(pressure_subcells_per_axis=2,traction_pa=1.,rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    args = parser.parse_args()
    report = measure()
    if args.check_against:
        compare(report,json.loads(args.check_against.read_bytes()))
    print(json.dumps(report,indent=2,allow_nan=False))
