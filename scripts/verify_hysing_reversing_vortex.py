"""Isolate the Hysing gas transport in a prescribed reversible single vortex."""
import argparse
import json
import math

from tensorfvm.vof_plic import advect_plic, reconstruct_gas_moments
from tensorfvm.vof_verification.cases import sample_faces, single_vortex_case
from tensorfvm.vof_verification.geometry import circle_cell_moments

if __package__:
    from .verify_hysing_moment_feedback import advance_phase_moments
else:
    from verify_hysing_moment_feedback import advance_phase_moments


METHODS = ("carried", "reconstructed", "split_plic")


def run(cells, duration=8.0, methods=METHODS):
    if cells < 4 or not (math.isfinite(duration) and duration > 0):
        raise ValueError("expected at least four cells and positive finite duration")
    case = single_vortex_case(T=duration)
    h = case.lx / cells
    # Equal quarter intervals; this limits dt times the speed scale / h to 0.25.
    steps = 4 * math.ceil(duration * case.speed_scale / h)
    dt = duration / steps
    radius = case.metadata["radius"]
    initial, exact_moments = circle_cell_moments(cells, cells, centre=case.metadata["centre"], radius=radius)
    area = math.pi * radius**2
    runs = {}
    for name in methods:
        if name not in METHODS:
            raise ValueError(f"unknown transport method: {name}")
        gas, moments = initial.clone(), exact_moments.clone()
        peak_drift = 0.
        samples = []
        for j in range(steps):
            u, v = sample_faces(case, cells, cells, j * dt, (j + 1) * dt)
            if name == "split_plic":
                gas = 1 - advect_plic(1 - gas, u, v, dt, h, h, order="xy" if j % 2 == 0 else "yx",
                                     split_compression=True, conservative_bounds=True)
            else:
                donor = moments if name == "carried" else reconstruct_gas_moments(1 - gas)
                gas, moments, _ = advance_phase_moments(gas, donor, u, v, dt, h, 1)
            peak_drift = max(peak_drift, abs(float((gas - initial).sum())) * h**2)
            if (j + 1) % (steps // 4) == 0:
                samples.append(dict(time_s=(j + 1) * dt,
                                    distance_to_initial_m2=float((gas - initial).abs().sum()) * h**2,
                                    peak_area_drift_m2=peak_drift))
        runs[name] = dict(samples=samples, terminal_area_error_m2=samples[-1]["distance_to_initial_m2"],
                          relative_return_error=samples[-1]["distance_to_initial_m2"] / area)
    return dict(cells_per_side=cells, duration_s=duration, steps=steps, dt_s=dt, radius_m=radius,
                centre_m=case.metadata["centre"], analytic_disk_area_m2=area,
                grid_disk_area_m2=float(initial.sum()) * h**2, methods=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    args = parser.parse_args()
    print(json.dumps([run(n, methods=args.methods) for n in args.cells], indent=2, allow_nan=False))
