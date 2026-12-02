"""Measure the stretching rate along reconstructed Case 2 interfaces as the skirt retreats."""
import argparse
import json

import torch

from tensorfvm.vof_plic import reconstruct
if __package__:
    from .extract_hysing_shape_reference import SKIRT_CUT_M, donor_band_slices
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_units import make_hysing_solver
else:
    from extract_hysing_shape_reference import SKIRT_CUT_M, donor_band_slices
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_units import make_hysing_solver


def facet_strain(alpha, u, v, dx, dy, method):
    """Physical length and t·D·t of each facet using cell-centred MAC gradients."""
    normal, cut = reconstruct(alpha, method=method, plane_tolerance=0.)
    ax, ay = normal.unbind(dim=-1)

    def projected_span(component, other):
        denominator = torch.where(component != 0., component, 1.)
        endpoints = (cut/denominator).clamp(0., 1.), ((cut-other)/denominator).clamp(0., 1.)
        return torch.where(component != 0., (endpoints[0]-endpoints[1]).abs(), 1.)

    length = torch.hypot(dx*projected_span(ax, ay), dy*projected_span(ay, ax))
    length = torch.where((alpha > 0.) & (alpha < 1.), length, 0.)
    # Opposite walls use slip on the vertical sides and no-slip on the lids.
    shear = alpha.new_zeros((alpha.shape[0]+1, alpha.shape[1]+1))
    shear[1:-1, 1:-1] = u[:,1:-1].diff(dim=0)/dy+v[1:-1].diff(dim=1)/dx
    shear[0,1:-1] = 2.*u[0,1:-1]/dy
    shear[-1,1:-1] = -2.*u[-1,1:-1]/dy
    shear_cell = .25*(shear[:-1,:-1]+shear[:-1,1:]+shear[1:,:-1]+shear[1:,1:])
    tx, ty = -ay/dy, ax/dx
    norm2 = tx.square()+ty.square()
    rate = (tx.square()*u.diff(dim=1)/dx + ty.square()*v.diff(dim=0)/dy + tx*ty*shear_cell)
    return length, rate/torch.where(norm2 > 0., norm2, 1.)


def observe(solver):
    h, dy = solver.dx, solver.dy
    length, rate = facet_strain(solver.alpha, solver.u, solver.v, h, dy, solver.tp.plic_reconstruction)
    rows, left, right = donor_band_slices(h, dy)
    donor = torch.zeros_like(length, dtype=torch.bool)
    donor[rows,left] = True
    donor[rows,right] = True
    skirt = torch.zeros_like(donor)
    skirt[:round(SKIRT_CUT_M/dy)] = True
    result = {}
    for name, mask in (("whole", torch.ones_like(donor)), ("donor_boxes", donor), ("skirt", skirt)):
        result[name] = dict(gas_area_m2=float((1.-solver.alpha[mask]).sum())*h*dy, phase_floors={})
        for floor in (.001, .01, .05):
            mixed = mask & (solver.alpha >= floor) & (solver.alpha <= 1.-floor)
            weights, rates = length[mixed], rate[mixed]
            total = float(weights.sum())
            extension = float((weights*rates.clamp_min(0.)).sum())
            compression = float((weights*(-rates).clamp_min(0.)).sum())
            result[name]["phase_floors"][str(floor)] = dict(facets=int(mixed.sum()), facet_length_m=total,
                extension_m_s=extension, compression_m_s=compression,
                mean_tangential_strain_s_inv=(extension-compression)/total if total else None)
    return dict(time_s=solver.time, regions=result)


def run(n):
    solver = make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, pressure_preconditioner="amg")
    samples = []
    for target in (2., 2.25, 2.4, 2.5):
        advance(solver,target)
        samples.append(observe(solver))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", nargs="+", type=int, choices=(16,32,64), default=(16,32,64))
    args = parser.parse_args()
    print(json.dumps({n:run(n) for n in args.cpd}, indent=2, allow_nan=False))
