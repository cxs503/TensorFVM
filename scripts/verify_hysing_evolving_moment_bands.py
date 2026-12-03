"""Compare coarse moment transport on a shared, time-evolving Hysing velocity history."""
import argparse
import json


from tensorfvm.vof_plic import reconstruct_gas_moments, restrict_centered_moments
if __package__:
    from .verify_hysing_geometric_overlap import advance, SKIRT_CUT_M
    from .verify_hysing_moment_feedback import advance_phase_moments
    from .verify_hysing_restricted_transport import coarsen_faces
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_geometric_overlap import advance, SKIRT_CUT_M
    from verify_hysing_moment_feedback import advance_phase_moments
    from verify_hysing_restricted_transport import coarsen_faces
    from verify_hysing_units import make_hysing_solver


def restrict_state(solver):
    gas = 1.-solver.alpha
    moments = reconstruct_gas_moments(solver.alpha)
    return restrict_centered_moments(gas, moments, (2, 2))


def replay(solver, end, *, anisotropic_bands=False):
    start = solver.time
    if end <= start:
        raise ValueError("end must follow the accepted starting time")
    h = 2*solver.dx
    cut = round(SKIRT_CUT_M/h)
    f, m = restrict_state(solver)
    initial = float(f.sum())*h*h
    skirt_initial = float(f[:cut].sum())*h*h
    states = {k:(f.clone(), m.clone()) for k in ("baseline", "centroid")}
    if anisotropic_bands:
        states["anisotropic"] = (f.clone(), m.clone())
    skirt_transfers = dict.fromkeys(states, 0.)
    steps = 0
    while solver.time < end:
        dt = min(solver.stable_time_step(), end-solver.time)
        u, v = coarsen_faces(solver.u, solver.v)
        for name, (gas, moments) in states.items():
            new, first, flux = advance_phase_moments(
                gas, moments, u, v, dt, h, 1, centroid_bands=name=="centroid",
                anisotropic_bands=name=="anisotropic", affine_velocity=True, transport_donor_moment=True)
            states[name] = new, first
            skirt_transfers[name] -= float(flux[0][cut].sum())*h*h
        solver.step(dt)
        steps += 1
    ref, ref_m = restrict_state(solver)
    result = dict(start_s=start, end_s=solver.time, fine_steps=steps, fine_dx_m=solver.dx,
                  initial_area_m2=initial, fine_area_m2=float(ref.sum())*h*h,
                  fine_skirt_area_m2=float(ref[:cut].sum())*h*h, profiles={})
    for name,(gas, moments) in states.items():
        diff, dm = gas-ref, moments-ref_m
        area = float(gas[:cut].sum())*h*h
        metrics = {}
        for label, rows in (("full",slice(None)), ("skirt",slice(cut))):
            metrics[label] = dict(area_l1_m2=float(diff[rows].abs().sum())*h*h,
                                  local_moment_l1_m3=(dm[rows].abs().sum(dim=(0,1))*h**3).tolist())
        result["profiles"][name] = dict(total_drift_m2=float(gas.sum())*h*h-initial,
            skirt_error_m2=area-result["fine_skirt_area_m2"],
            skirt_transfer_m2=skirt_transfers[name], skirt_budget_defect_m2=area-skirt_initial-skirt_transfers[name],
            bounds=[float(gas.min()),float(gas.max())], regions=metrics)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, default=16)
    parser.add_argument("--start", type=float, default=2.4)
    parser.add_argument("--end", type=float, default=2.5)
    parser.add_argument("--anisotropic-bands", action="store_true", help="also evolve covariance-weighted centroid strips")
    args = parser.parse_args()
    if args.cpd < 16 or args.cpd%16 or not 0. <= args.start < args.end <= 3.:
        parser.error("use an aligned grid and increasing times in [0,3]")
    solver = make_hysing_solver(2,args.cpd,"plic",mass_momentum=True,conservative_stress=True,
                                harmonic_vertex=True,record_plic_fluxes=True,pressure_preconditioner="amg",exact_disc=True)
    advance(solver,args.start)
    print(json.dumps(replay(solver,args.end,anisotropic_bands=args.anisotropic_bands),indent=2,allow_nan=False))
