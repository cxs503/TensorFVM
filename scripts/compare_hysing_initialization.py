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
            a.get("feedback_dt_factor", 1.) != b.get("feedback_dt_factor", 1.) or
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


def compare_phase_runs(sampled, integrated, directory):
    """Compare initial geometry at fixed model settings, preserving each adaptive time grid."""
    if __package__:
        from .compare_hysing_momentum_history import compare as compare_histories
        from .verify_hysing_featflow import records, summarize_phase_trajectories
    else:
        from compare_hysing_momentum_history import compare as compare_histories
        from verify_hysing_featflow import records, summarize_phase_trajectories

    if not all(run.get("paired_phase") for run in (sampled, integrated)):
        raise ValueError("both reports must contain paired phase transport histories")
    is_moment_pair = (
        sampled.get("exact_disc")
        and integrated.get("exact_disc")
        and sampled["start_s"] == 0.0
        and not sampled.get("exact_start_moments")
        and integrated.get("exact_start_moments")
    )
    is_disk_pair = (
        not sampled.get("exact_disc")
        and integrated.get("exact_disc")
        and not any(r.get("exact_start_moments") for r in (sampled, integrated))
    )
    if not (is_moment_pair or is_disk_pair):
        raise ValueError(
            "supply matched disk quadratures or matched initial moment reconstructions"
        )
    labels = (
        ("reconstructed_moments", "integrated_moments")
        if is_moment_pair
        else ("sampled", "integrated")
    )
    if sampled.get("phase_curvature", "height_facet") != integrated.get(
        "phase_curvature", "height_facet"
    ):
        raise ValueError("inconsistent phase curvature")
    if sampled.get("phase_subcycles", 1) != integrated.get("phase_subcycles", 1):
        raise ValueError("inconsistent number of phase subcycles")
    if sampled.get("donor_relaxation_time_s") != integrated.get("donor_relaxation_time_s"):
        raise ValueError("inconsistent donor relaxation time")
    if sampled.get("reconstruction_weight") != integrated.get("reconstruction_weight"):
        raise ValueError("inconsistent donor reconstruction weight")
    if sampled.get("donor_volume_fit") != integrated.get("donor_volume_fit"):
        raise ValueError("inconsistent donor volume fit")
    if sampled.get("affine_component") != integrated.get("affine_component"):
        raise ValueError("inconsistent affine transport component")
    if sampled.get("affine_phase_velocity",False) != integrated.get("affine_phase_velocity",False):
        raise ValueError("inconsistent phase velocity reconstruction")
    if sampled.get("compare_reconstructed_transport",False) != integrated.get("compare_reconstructed_transport",False):
        raise ValueError("inconsistent transport moment initialization")
    if sampled.get("uniform_residual",False) != integrated.get("uniform_residual",False):
        raise ValueError("inconsistent residual density")
    if sampled.get("transport_donor_moment", False) != integrated.get("transport_donor_moment", False):
        raise ValueError("inconsistent transverse donor moment")
    controls = (
        "cpd",
        "start_s",
        "end_s",
        "material_transport",
        "throughflow",
        "multidimensional",
        "corrected_momentum",
        "source",
        "files_sha256",
        "moment_curvature",
        "aligned_normals",
        "facet_radius",
        "sharp_jump",
        "surface_stress",
        "match_work",
    )
    for key in controls:
        if sampled[key] != integrated[key]:
            raise ValueError(f"inconsistent phase transport control: {key}")
    original = list(records(directory, 2))
    if sampled["files_sha256"] != {g: d for g, _, _, d in original}:
        raise ValueError("published reference digests differ from the run")
    histories = {g: t for g, t, _, _ in original}
    geometry = initial_disks(sampled["cpd"])
    result = dict(controls={k: sampled[k] for k in controls}, initial=geometry)
    for key, run in zip(labels, (sampled, integrated)):
        initial_area = geometry[
            "integrated_area_m2" if run.get("exact_disc") else "sampled_area_m2"
        ]
        if abs(run.get("initial_gas_area_m2", initial_area) - initial_area) > 1.0e-14:
            raise ValueError("recorded initial area differs from reconstructed disk")
        methods = {name: dict(data) for name, data in run["methods"].items()}
        holdout = summarize_phase_trajectories(
            methods, run["paired_history"], histories
        )
        compared = compare_histories(
            dict(run, methods=methods, reference_holdout=holdout)
        )
        result[key] = {
            method: compared[method] for method in ("native_plic", "phase_moments")
        }
        result[key]["trajectory_interval_s"] = compared["trajectory_interval_s"]
        result[key]["observed_area_drift_m2"] = {
            method: max(
                abs(f["bubble"][branch]["area_m2"] - initial_area)
                for f in run["paired_history"]
            )
            for method, branch in (
                ("native_plic", "plic_donor"),
                ("phase_moments", "moments"),
            )
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampled", type=Path)
    parser.add_argument("integrated", type=Path)
    parser.add_argument("--phase-references",type=Path,help="compare paired phase histories against the original FeatFlow directory")
    args = parser.parse_args()
    reports = [json.loads(p.read_text()) for p in (args.sampled, args.integrated)]
    result = (compare_phase_runs(*reports,args.phase_references) if args.phase_references
              else compare(*(r["runs"] for r in reports)))
    print(json.dumps(result, indent=2, allow_nan=False))
