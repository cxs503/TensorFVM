"""Compare same-grid initial disks and final Case 2 measurements from drainage reports."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_units import make_hysing_solver


def initial_disks(n):
    h = .5/n
    sampled = 1. - make_hysing_solver(2, n, "plic").alpha
    exact = 1. - make_hysing_solver(2, n, "plic", exact_disc=True).alpha
    return dict(analytic_area_m2=math.pi/16., sampled_area_m2=float(sampled.sum())*h*h,
                integrated_area_m2=float(exact.sum())*h*h,
                l1_difference_m2=float((sampled-exact).abs().sum())*h*h,
                max_cell_fraction_difference=float((sampled-exact).abs().max()))


def endpoint(run):
    final = run["snapshots"][-1]
    return dict(centroid_y_m=final["centroid_y_m"], rise_velocity_m_s=final["rise_velocity_m_s"],
                detached_loops=final["gas_loops"][1:], references={
                    group: dict(skirt_jaccard=v["skirt"]["grid_jaccard"], skirt_l1_m2=v["skirt"]["l1_m2"],
                                band_jaccard=v["band_overlap"],
                                terminal_errors=run["terminal_trajectory_errors"][group])
                    for group, v in run["references"].items()})


def compare(sampled, integrated):
    if sampled.keys() != integrated.keys():
        raise ValueError("paired reports must contain identical resolutions")
    report = {}
    for n in sampled:
        a, b = sampled[n], integrated[n]
        if (a.get("exact_disc", False) or not b["exact_disc"] or
            a["pressure_preconditioner"] != b["pressure_preconditioner"] or
            a["late_curvature"] != b["late_curvature"] or
            a["late_reconstruction"] != b["late_reconstruction"] or
            a.get("curvature_start_s", 2.5) != b.get("curvature_start_s", 2.5) or
            a.get("reconstruction_start_s", 2.5) != b.get("reconstruction_start_s", 2.5) or
            a.get("plic_gravity", False) != b.get("plic_gravity", False) or
            a.get("directional_momentum", False) != b.get("directional_momentum", False) or
            a.get("half_face_velocities", False) != b.get("half_face_velocities", False) or
            a.get("implicit_viscous_stress", False) != b.get("implicit_viscous_stress", False) or
            a.get("flux_corrected_momentum", False) != b.get("flux_corrected_momentum", False) or
            a.get("momentum_start_s", 0.) != b.get("momentum_start_s", 0.) or
            a.get("viscous_theta", 1.) != b.get("viscous_theta", 1.) or
            a.get("dt_factor", 1.) != b.get("dt_factor", 1.) or
            a.get("late_dt_factor", 1.) != b.get("late_dt_factor", 1.) or
            any(r["snapshots"][-1]["time_s"] != 3. for r in (a, b))):
            raise ValueError("comparison requires paired 3 s runs with only the initial disk changed")
        metrics = initial_disks(int(n))
        for run, name in ((a, "sampled_area_m2"), (b, "integrated_area_m2")):
            if "initial_gas_m2" in run and abs(run["initial_gas_m2"]-metrics[name]) > 1.e-14:
                raise ValueError("recorded initial area differs from reconstructed initial field")
        report[n] = dict(initial=metrics, pressure_preconditioner=a["pressure_preconditioner"],
                         late_reconstruction=a["late_reconstruction"], late_curvature=a["late_curvature"],
                         sampled=endpoint(a), integrated=endpoint(b))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampled", type=Path)
    parser.add_argument("integrated", type=Path)
    args = parser.parse_args()
    runs = [json.loads(p.read_text())["runs"] for p in (args.sampled, args.integrated)]
    print(json.dumps(compare(*runs), indent=2, allow_nan=False))
