"""Separate dimensional covariance of capillary face work from trajectory drift."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.two_phase_vof import balanced_csf_face_forces
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def face_work(alpha, h, length, speed, density, model):
    pressure_unit = density*speed**2
    tension = 1.96/(pressure_unit*length)
    spacing = h/length
    forces = balanced_csf_face_forces(alpha,tension,spacing,spacing,curvature=model)
    return [force * spacing * pressure_unit for force in forces]


def measure(assets):
    n=24
    h=.5/n
    initial=make_hysing_solver(2,n,"plic",exact_disc=True).alpha
    rows=[]
    for state, file in [('initial',None),('youngs','case2_curvature_resolved_history_24.json'),
                        ('elvira','case2_resolved_elvira_history_24.json')]:
        if file:
            archive=json.loads((assets/file).read_bytes())
            if (archive['case'], archive['cpd'], archive['time_s'][-1]) != (2,n,3.):
                raise ValueError("unexpected Hysing state")
            alpha=torch.tensor(archive['terminal_liquid_fraction'],dtype=torch.float64)
        else:
            alpha=initial
        for weighting in ('resolved','length'):
            model=f'height_circular_{weighting}_extension'
            si=face_work(alpha,h,1.,1.,1.,model)
            ref_peak=max(face.abs().max().item() for face in si)
            if not ref_peak>0:
                raise ArithmeticError("no capillary work on this field")
            disk_reference = {}
            if state == 'initial':
                # The centre at (0.5,0.5) lies between two cell centres.
                # Average the two rightward and two upward centre-to-wall paths.
                centre = round(.5/h)
                x_jump = -si[0][centre-1:centre+1,centre:].sum(dim=1).mean().item()
                y_jump = -si[1][centre:,centre-1:centre+1].sum(dim=0).mean().item()
                disk_reference = dict(analytic_jump_Pa=1.96/.25, x_jump_Pa=x_jump,
                                      y_jump_Pa=y_jump, x_jump_error_Pa=x_jump-1.96/.25,
                                      y_jump_error_Pa=y_jump-1.96/.25)
            for length,velocity,rho in ((.5,.7,1000.),(.37,.43,823.)):
                scaled=face_work(alpha,h,length,velocity,rho,model)
                error=torch.cat([(a-b).flatten() for a,b in zip(si,scaled)])
                if not torch.isfinite(error).all():
                    raise ArithmeticError("nonfinite capillary discrepancy")
                if error.abs().max().item() > 1e-11*max(1.,ref_peak):
                    raise ArithmeticError("frozen-state face work differs between unit systems")
                rows.append(dict(**disk_reference, state=state, weighting=weighting, length_m=length,
                                 velocity_m_s=velocity, density_kg_m3=rho,
                                 peak_face_work_Pa=ref_peak, max_difference_Pa=error.abs().max().item(),
                                 rms_difference_Pa=error.square().mean().sqrt().item()))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('assets',type=Path)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    rows=measure(args.assets)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
