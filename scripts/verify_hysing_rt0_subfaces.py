"""Measure a rising bubble whose phase flux uses the two projected half faces."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_pressure_link_history import run
from tensorfvm.twophase_gap.hysing_subfaces import SubfaceStressSolver


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("--cells",type=int,default=8)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=dict(model="rt0_subcell_face_transport",**run(args.reference,2,args.cells,None,3.,
                terminal_shape=True,solver_type=SubfaceStressSolver))
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
