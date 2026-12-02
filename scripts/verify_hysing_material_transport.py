"""Compare passive material quadrature with Case 2 PLIC transport on identical MAC steps."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

from tensorfvm.vof_verification.geometry import circle_alpha, disk_rect_area
from tensorfvm.vof_plic import cut_area, cut_centered_moments, reconstruct
if __package__:
    from .extract_hysing_shape_reference import SKIRT_CUT_M
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_units import make_hysing_solver
else:
    from extract_hysing_shape_reference import SKIRT_CUT_M
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_units import make_hysing_solver


def gas_markers(alpha, dx, dy, subdivisions):
    """One weighted centroid for each PLIC gas intersection with a subcell."""
    if subdivisions < 1:
        raise ValueError("use a positive number of subdivisions")
    normal, cut = reconstruct(alpha, method="youngs", plane_tolerance=0.)
    # Very small volume fractions are retained in the quadrature.
    j, i = torch.where(alpha < 1.)
    n = normal[j,i]
    ax, ay = n.unbind(dim=-1)
    points, weights = [], []
    fraction = alpha[j,i]
    m = subdivisions
    for row in range(m):
        for col in range(m):
            gas = cut_area(-ax, -ay, -(m*cut[j,i]-ax*col-ay*row))
            gas = torch.where(fraction == 0., 1., gas)
            active = gas > 0.
            if not active.any():
                continue
            weight = gas[active]
            moments = cut_centered_moments(weight, -n[active])
            x = (i[active]+(col+.5+moments[:,0]/weight)/m)*dx
            y = (j[active]+(row+.5+moments[:,1]/weight)/m)*dy
            points.append(torch.stack((x,y), dim=1))
            weights.append(weight*dx*dy/m**2)
    if not points:
        return np.empty((0,2)), np.empty(0)
    return torch.cat(points).numpy(), torch.cat(weights).numpy()


def mac_velocity(points, u, v, dx, dy):
    """Interpolate normal flux linearly across each cell on a sealed grid."""
    ny, nx = u.shape[0], v.shape[1]
    x, y = points[:,0]/dx, points[:,1]/dy
    i = np.clip(np.floor(x).astype(int), 0, nx-1)
    j = np.clip(np.floor(y).astype(int), 0, ny-1)
    vx = u[j,i]+(x-i)*(u[j,i+1]-u[j,i])
    vy = v[j,i]+(y-j)*(v[j+1,i]-v[j,i])
    return np.column_stack((vx,vy))


def transport(points, u, v, dx, dy, dt, substeps):
    if substeps < 1:
        raise ValueError("use at least one marker substep")
    h = dt/substeps
    for _ in range(substeps):
        half = points+.5*h*mac_velocity(points,u,v,dx,dy)
        points = points+h*mac_velocity(half,u,v,dx,dy)
    return points


def inventory_control(cpd, radius, subdivisions):
    """Move an off-centre disk upward across a horizontal cut at unit speed."""
    h, length = .5/cpd, .375
    size = round(length/h)
    cut = length/2
    cx, cy = cut+.23*h, cut-radius
    alpha = 1.-circle_alpha(size,size,length,length,(cx,cy),radius)
    u = np.zeros((size,size+1))
    v = np.ones((size+1,size))
    points, weights = gas_markers(alpha,h,h,subdivisions)
    area = math.pi*radius**2
    rows = []
    for displacement in np.linspace(0.,2.*radius,33):
        moved = transport(points,u,v,h,h,displacement,1)
        measured = float(weights[moved[:,1]<cut].sum())
        exact = disk_rect_area(cx,cy+displacement,radius,0.,length,0.,cut)
        rows.append(dict(displacement_m=displacement, measured_m2=measured, exact_m2=exact,
                         error_per_disk=(measured-exact)/area))
    return dict(cells_per_parent_diameter=cpd, subdivisions=subdivisions, radius_m=radius,
                max_error_per_disk=max(abs(obs["error_per_disk"]) for obs in rows), observations=rows)


def trace(solver, subdivisions=(2,4), substeps=(1,)):
    meshes = {}
    if not subdivisions or not substeps or min(substeps) < 1 or min(subdivisions) < 1:
        raise ValueError("use positive quadrature and integration counts")
    for m in subdivisions:
        points, weights = gas_markers(solver.alpha, solver.dx, solver.dy, m)
        if weights.size == 0:
            raise ValueError("the starting field contains no gas to track")
        for steps in substeps:
            meshes[m,steps] = [points,weights]
    def snapshot():
        a = 1.-solver.alpha
        row = round(SKIRT_CUT_M/solver.dy)
        area = solver.dx*solver.dy
        return dict(time_s=solver.time, gas_m2=float(a.sum())*area,
                    plic_skirt_m2=float(a[:row].sum())*area,
                    material=[dict(subdivisions=m, substeps=steps, gas_m2=float(w.sum()),
                                   skirt_m2=float(w[p[:,1]<SKIRT_CUT_M].sum()), gas_centroid_y_m=float((p[:,1]*w).sum()/w.sum()))
                              for (m,steps),(p,w) in meshes.items()])
    rows = [snapshot()]
    for target in (2.25,2.4,2.5,2.75,3.):
        while solver.time < target:
            end = 2.5 if target <= 2.5 else 3.
            dt = min(end-solver.time, solver.stable_time_step())
            u, v = solver.u.numpy(), solver.v.numpy()
            for (_,steps),state in meshes.items():
                state[0] = transport(state[0],u,v,solver.dx,solver.dy,dt,steps)
            solver.step(dt)
        rows.append(snapshot())
    return rows


def run(n, subdivisions, substeps):
    solver = make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, pressure_preconditioner="amg")
    advance(solver,2.)
    return trace(solver,subdivisions,substeps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", default=(16,32), choices=(16,32,64))
    parser.add_argument("--subdivisions", type=int, nargs="+", default=(2,4))
    parser.add_argument("--substeps", type=int, nargs="+", default=(1,2))
    parser.add_argument("--inventory-control", action="store_true", help="translate a TP2D-area disk across a cut")
    args = parser.parse_args()
    if args.inventory_control:
        directory = Path(__file__).resolve().parents[1]/"docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
        ref = json.loads((directory/"hysing_shape_reference.json").read_text())["cases"]["2"]["TP2D"]
        radius = math.sqrt(ref["digitized_traces"][1]["chord_closed_area_m2"]/math.pi)
        runs = [inventory_control(n, radius, m) for n in args.cpd for m in args.subdivisions]
        print(json.dumps(dict(source=ref["source"], runs=runs), indent=2, allow_nan=False))
        raise SystemExit
    print(json.dumps({n:run(n,args.subdivisions,args.substeps) for n in args.cpd},indent=2,allow_nan=False))
