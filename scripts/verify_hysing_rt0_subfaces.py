"""Measure a rising bubble whose phase flux uses the two projected half faces."""
import argparse
import json
from functools import partial
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_pressure_link_history import run
from tensorfvm.twophase_gap.hysing_subfaces import RetainedSubfaceStressSolver, SubfaceStressSolver


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("--cells",type=int,default=8)
    p.add_argument("--check-against",type=Path)
    p.add_argument("--retain-refined-velocity", action="store_true")
    p.add_argument("--parent-face-transport", action="store_true",
                   help="advect PLIC with the parent face mean and keep the same refined Stokes solve")
    p.add_argument("--directional-momentum", action="store_true",
                   help="use opposing phase transfers separately in material momentum transport")
    args=p.parse_args()
    if args.parent_face_transport and args.directional_momentum:
        p.error("directional momentum requires projected half-face transport")
    model = "rt0_retained_subcell_transport" if args.retain_refined_velocity else "rt0_subcell_face_transport"
    solver_type = RetainedSubfaceStressSolver if args.retain_refined_velocity else SubfaceStressSolver
    if args.parent_face_transport:
        solver_type = partial(solver_type, subface_transport=False)
        model = ("rt0_retained_parent_face_transport" if args.retain_refined_velocity
                 else "rt0_parent_face_transport")
    if args.directional_momentum:
        solver_type = partial(solver_type, directional_momentum=True)
        model += "_directional_momentum"
    result=dict(model=model,**run(args.reference,2,args.cells,None,3.,
                terminal_shape=True,solver_type=solver_type))
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
