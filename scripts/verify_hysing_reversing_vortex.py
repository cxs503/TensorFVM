"""Isolate the Hysing gas transport in a prescribed reversible single vortex."""
import argparse
import json
import math

from tensorfvm.vof_plic import advect_plic, linear_half_face_velocities, reconstruct_gas_moments
from tensorfvm.vof_verification.cases import sample_faces, single_vortex_case
from tensorfvm.vof_verification.geometry import circle_cell_moments

if __package__:
    from .hysing_vortex_reference import reference_observations
    from .verify_hysing_moment_feedback import advance_phase_moments
else:
    from hysing_vortex_reference import reference_observations
    from verify_hysing_moment_feedback import advance_phase_moments


METHODS = ("carried", "reconstructed", "split_plic")


PROFILE_METHODS = ("split_plic_halves", "split_plic_linear", "split_plic_spline_halves", "split_plic_spline", "split_plic_quadratic")


def run(cells, duration=8.0, methods=METHODS, *, reference_vertices=None, max_courant=.25, spline_subfaces=4):
    if cells < 4 or not (math.isfinite(duration) and duration > 0):
        raise ValueError("expected at least four cells and positive finite duration")
    case = single_vortex_case(T=duration)
    h = case.lx / cells
    # Round up to equal quarter intervals while respecting the requested time-step bound.
    if not 0 < max_courant <= 1:
        raise ValueError("max_courant must be in (0, 1]")
    steps = 4 * math.ceil(duration * case.speed_scale / (4 * h * max_courant))
    dt = duration / steps
    radius = case.metadata["radius"]
    initial, exact_moments = circle_cell_moments(cells, cells, centre=case.metadata["centre"], radius=radius)
    area = math.pi * radius**2
    evidence = {}
    if reference_vertices is not None:
        reference, checks = reference_observations(case, cells, reference_vertices, initial)
        evidence["material_contour_refinement"] = checks
    runs = {}
    for name in methods:
        if name not in METHODS + PROFILE_METHODS:
            raise ValueError(f"unknown transport method: {name}")
        gas, moments = initial.clone(), exact_moments.clone()
        peak_drift = 0.
        samples = []
        for j in range(steps):
            u, v = sample_faces(case, cells, cells, j * dt, (j + 1) * dt)
            if name == "split_plic" or name in PROFILE_METHODS:
                linear = name == "split_plic_linear"
                halves = name == "split_plic_halves"
                multi = name == "split_plic_spline"
                quadratic = name == "split_plic_quadratic"
                if name == "split_plic_spline_halves" or multi or quadratic:
                    import torch
                    from tensorfvm.vof_verification.stream_function import MACStreamFunction

                    field = MACStreamFunction(u.numpy(), v.numpy(), h, h)
                    profiles = (field.quadratic_face_samples() if quadratic else
                                field.subface_means(spline_subfaces if multi else 2))
                    u, v = (torch.from_numpy(component) for component in profiles)
                    halves = not (multi or quadratic)
                elif linear or halves:
                    u, v = linear_half_face_velocities(u, v, endpoints=linear)
                gas = 1 - advect_plic(1 - gas, u, v, dt, h, h, order="xy" if j % 2 == 0 else "yx",
                                     split_compression=True, conservative_bounds=True,
                                     half_face_velocities=halves, linear_face_flux=linear, subface_velocities=multi,
                                     quadratic_face_flux=quadratic)
            else:
                donor = moments if name == "carried" else reconstruct_gas_moments(1 - gas)
                gas, moments, _ = advance_phase_moments(gas, donor, u, v, dt, h, 1)
            peak_drift = max(peak_drift, abs(float((gas - initial).sum())) * h**2)
            if (j + 1) % (steps // 4) == 0:
                samples.append(dict(time_s=(j + 1) * dt,
                                    distance_to_initial_m2=float((gas - initial).abs().sum()) * h**2,
                                    peak_area_drift_m2=peak_drift))
                if reference_vertices is not None:
                    exact = reference[(j + 1) // (steps // 4)]
                    samples[-1]["shape_error_m2"] = float((gas-exact).abs().sum())*h**2
        runs[name] = dict(samples=samples, terminal_area_error_m2=samples[-1]["distance_to_initial_m2"],
                          relative_return_error=samples[-1]["distance_to_initial_m2"] / area)
    if "split_plic_spline" in runs:
        runs["split_plic_spline"]["subfaces_per_face"] = spline_subfaces
    return dict(cells_per_side=cells, duration_s=duration, actual_courant=dt*case.speed_scale/h, steps=steps, dt_s=dt, radius_m=radius,
                centre_m=case.metadata["centre"], analytic_disk_area_m2=area,
                grid_disk_area_m2=float(initial.sum()) * h**2, methods=runs, **evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--methods", choices=METHODS + PROFILE_METHODS, nargs="+", default=METHODS)
    parser.add_argument("--reference-vertices", type=int, help="compare intermediate shapes with an advected material contour")
    parser.add_argument("--max-courant", type=float, default=.25, help="upper bound on dt times speed scale divided by cell width")
    parser.add_argument("--spline-subfaces", type=int, default=4, help="equal strips per face for split_plic_spline")
    args = parser.parse_args()
    print(json.dumps([run(n, methods=args.methods, reference_vertices=args.reference_vertices, max_courant=args.max_courant, spline_subfaces=args.spline_subfaces) for n in args.cells], indent=2, allow_nan=False))
