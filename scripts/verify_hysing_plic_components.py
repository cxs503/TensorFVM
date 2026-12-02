"""Measure connected gas area using intersections of adjacent reconstructed face traces."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.vof_plic import plane_constant, reconstruct, shared_gas_apertures
if __package__:
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_reference_grid import cell_fractions
else:
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_reference_grid import cell_fractions


def plane_control():
    """Check independent oblique cuts by optimizing a point on their common face."""
    rng = np.random.default_rng(117)
    count = 96
    angles = rng.uniform(-np.pi,np.pi,size=(count,2))
    normals = torch.from_numpy(np.stack((np.cos(angles),np.sin(angles)),axis=-1))
    alpha = torch.from_numpy(rng.uniform(.02,.98,size=(count,2)))
    cuts = plane_constant(alpha,normals)
    errors = []
    for axis in (0,1):
        if axis == 0:
            measured = shared_gas_apertures(alpha,normals,cuts)[0].flatten()
        else:
            measured = shared_gas_apertures(alpha.T,normals.transpose(0,1),cuts.T)[1].flatten()
        for normal, cut, aperture in zip(normals.numpy(),cuts.numpy(),measured.tolist()):
            # A scalar coordinate t ranges along the face. The left/bottom
            # cell sees normal coordinate 1, the right/top cell sees 0.
            matrix = -normal[:, [1-axis]]
            rhs = normal[:,axis]*np.array([1.,0.])-cut
            lo = linprog([1.],A_ub=matrix,b_ub=rhs,bounds=[(0.,1.)])
            if lo.status == 2:
                expected = 0.
            else:
                hi = linprog([-1.],A_ub=matrix,b_ub=rhs,bounds=[(0.,1.)])
                if not lo.success or not hi.success:
                    raise RuntimeError("aperture reference linear program failed")
                expected = -hi.fun-lo.fun
            errors.append(aperture-expected)
    return dict(seed=117,pairs_per_axis=count,max_abs=float(np.max(np.abs(errors))),
                rms=float(np.sqrt(np.mean(np.square(errors)))))


def inventory(alpha, spacing, contact_floors, method="youngs"):
    normal, cut = reconstruct(alpha, method=method, plane_tolerance=0.)
    xface, yface = [x.detach().cpu().numpy() for x in shared_gas_apertures(alpha,normal,cut)]
    gas = (1.-alpha).detach().cpu().numpy()
    return inventory_from_faces(gas, spacing, xface, yface, contact_floors)


def inventory_from_faces(gas, spacing, xface, yface, contact_floors):
    ids = np.arange(gas.size).reshape(gas.shape)
    wet = gas > 1.e-12
    areas = gas.ravel() * spacing**2
    rows = []
    for floor in contact_floors:
        x = (xface > floor) & wet[:,:-1] & wet[:,1:]
        y = (yface > floor) & wet[:-1] & wet[1:]
        start = np.concatenate((ids[:,:-1][x],ids[:-1][y]))
        end = np.concatenate((ids[:,1:][x],ids[1:][y]))
        graph = coo_matrix((np.ones(len(start),dtype=bool),(start,end)), shape=(gas.size,gas.size))
        _, labels = connected_components(graph, directed=False)
        active = wet.ravel()
        sums = np.bincount(labels[active], weights=areas[active])
        masses = np.sort(sums[sums > 0.])[::-1]
        rows.append(dict(minimum_shared_face_fraction=floor, gas_cell_floor=1.e-12,
                         count=len(masses), parent_m2=float(masses[0]) if len(masses) else 0.,
                         detached_m2=float(masses[1:].sum()), largest_detached_m2=masses[1:5].tolist(),
                         excluded_m2=float(areas[~active].sum()), total_m2=float(areas.sum())))
    return rows


def bridge_control(method):
    """Rotate and translate a connected dumbbell with exact polygonal cell averages."""
    n = 64
    h = 1./n
    rows = []
    for widths in (.25,.5,1.,2.):
        neck = .5*widths*h
        # Two equal rectangular lobes connected through a narrow central strip.
        outline = np.array([[-.27,-.09],[-.09,-.09],[-.09,-neck],[.09,-neck],
                            [.09,-.09],[.27,-.09],[.27,.09],[.09,.09],
                            [.09,neck],[-.09,neck],[-.09,.09],[-.27,.09]])
        exact_area = 2*.18**2 + .18*2*neck
        for degrees in (0.,17.,43.,90.):
            angle = np.deg2rad(degrees)
            transform = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            for offset in (0.,.25):
                vertices = outline @ transform.T + np.array([.5+offset*h,.5-offset*h])
                gas = cell_fractions([vertices.tolist()],n,n,h,h)
                b = inventory(1.-gas,h,(1.e-8,),method)[0]
                rows.append(dict(neck_width_cells=widths,rotation_deg=degrees,offset_cells=offset,
                                 reference_area_m2=exact_area,**b))
    return dict(reconstruction=method,cells_per_m=n,native_components=1,runs=rows)


def run(directory,n,references_only,affine,method):
    h = .5/n
    refs = {}
    for group, _, traces, hashes in records(directory,2):
        alpha = 1.-cell_fractions(traces,2*n,4*n,h,h)
        refs[group] = dict(files_sha256=hashes,native_contours=len(traces),
                           inventory=inventory(alpha,h,(0.,1.e-8,.01,.1),method))
    result = dict(cpd=n,source=SOURCE,reference=refs,reconstruction=method)
    if not references_only:
        solver = make_hysing_solver(2,n,"plic",mass_momentum=True,conservative_stress=True,
                                    harmonic_vertex=True,pressure_preconditioner="amg",
                                    flux_corrected_momentum=True,implicit_viscous_stress=True)
        advance(solver,1.5)
        solver.tp.csf_curvature = "component_facet"
        solver.tp.plic_linear_face_flux = affine
        advance(solver,3.)
        result.update(time_s=solver.time,affine_face=affine,
                      numerical=inventory(solver.alpha,h,(0.,1.e-8,.01,.1),method))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--plane-control",action="store_true")
    control.add_argument("--bridge-control",action="store_true")
    parser.add_argument("--reconstruction", choices=("youngs","elvira","lvira"), default="youngs",
                        help="PLIC normal used for observation of the transported or reference field")
    parser.add_argument("--cpd",type=int,nargs="+",default=[32])
    parser.add_argument("--references-only",action="store_true")
    parser.add_argument("--linear-face-flux",action="store_true")
    args = parser.parse_args()
    if any(n < 8 or n % 8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    if args.plane_control:
        result = plane_control()
    elif args.bridge_control:
        result = bridge_control(args.reconstruction)
    elif args.directory is None:
        parser.error("supply a FeatFlow directory for reference or solver comparisons")
    else:
        result = [run(args.directory,n,args.references_only,args.linear_face_flux,args.reconstruction) for n in args.cpd]
    print(json.dumps(result,indent=2,allow_nan=False))
