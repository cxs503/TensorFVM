"""Compare detached-gas histories for Hysing Case 2 under paired transport discretizations."""

import argparse
import json
from pathlib import Path


def threshold_series(history, method, threshold):
    return [
        next(row for row in frame["methods"][method] if row["threshold"] == threshold)
        for frame in history
    ]


def entry_bracket(times, index):
    """Last preceding observation and first qualifying observation, or the initial instant."""
    if index is None:
        return None
    return [times[max(0, index - 1)], times[index]]


def branch(run, method):
    history = run["paired_history"]
    times = [frame["time_s"] for frame in history]
    if (
        len(times) != run["steps"] + 1
        or times[0] != run["start_s"]
        or times[-1] != run["end_s"]
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise ValueError(
            "history must contain the initial state and every accepted time step"
        )
    summary = []
    for threshold in (0.1, 0.5):
        rows = threshold_series(history, method, threshold)
        for side in ("left", "right"):
            sats = [r["satellites"][side] for r in rows]
            present = [s["numerical"] is not None for s in sats]
            first = next((i for i, p in enumerate(present) if p), None)
            final_start = (
                max((i + 1 for i, p in enumerate(present) if not p), default=0)
                if present[-1]
                else None
            )
            summary.append(
                dict(
                    threshold=threshold,
                    side=side,
                    first_seen_s=entry_bracket(times, first),
                    final_episode_start_s=entry_bracket(times, final_start),
                    terminal=sats[-1],
                    presence_episodes=sum(
                        p and (i == 0 or not present[i - 1])
                        for i, p in enumerate(present)
                    ),
                )
            )
    return dict(
        steps=run["steps"],
        terminal_errors=run["methods"][method]["errors"],
        observations=summary,
    )


def compare(donor, corrected=None):
    if corrected and (
        donor.get("multidimensional") or corrected.get("multidimensional")
    ):
        raise ValueError("expected donor and axis-corrected momentum comparisons")
    phase = donor.get("paired_phase", False)
    if corrected and (phase or corrected.get("paired_phase")):
        raise ValueError("phase transport comparisons require common observation times")
    together = corrected is None
    if together:
        if not (phase or donor.get("paired_momentum")):
            raise ValueError("a single run must include paired transport histories")
        corrected = donor
        donor_key, corr_key = (
            ("alternate_momentum", "moments")
            if donor["corrected_momentum"]
            else ("moments", "alternate_momentum")
        )
        if donor.get("multidimensional"):
            donor_key, corr_key = "alternate_momentum", "moments"
        if phase:
            donor_key, corr_key = "plic_donor", "moments"
    else:
        if donor["corrected_momentum"] or not corrected["corrected_momentum"]:
            raise ValueError("supply the donor run first and the corrected run second")
        if donor.get("phase_subcycles", 1) != corrected.get("phase_subcycles", 1):
            raise ValueError("inconsistent number of phase subcycles")
        if donor.get("feedback_dt_factor", 1.) != corrected.get("feedback_dt_factor", 1.):
            raise ValueError("inconsistent feedback time-step factor")
        if donor.get("donor_relaxation_time_s") != corrected.get("donor_relaxation_time_s"):
            raise ValueError("inconsistent donor relaxation time")
        if donor.get("reconstruction_weight") != corrected.get("reconstruction_weight"):
            raise ValueError("inconsistent donor reconstruction weight")
        if donor.get("donor_volume_fit") != corrected.get("donor_volume_fit"):
            raise ValueError("inconsistent donor volume fit")
        if donor.get("affine_component") != corrected.get("affine_component"):
            raise ValueError("inconsistent affine transport component")
        for key in (
            "cpd",
            "exact_disc",
            "exact_start_moments",
            "transport_donor_moment",
            "uniform_residual",
            "compare_reconstructed_transport",
            "compare_facet_gravity",
            "compare_viscous_sdirk2",
            "affine_phase_velocity",
            "start_s",
            "end_s",
            "source",
            "files_sha256",
            "match_work",
            "surface_stress",
            "aligned_normals",
            "facet_radius",
            "moment_curvature",
            "sharp_jump",
        ):
            if donor.get(key, False) != corrected.get(key, False):
                raise ValueError(f"inconsistent run setting: {key}")
        donor_key = corr_key = "moments"
    result = dict(
        cpd=donor["cpd"],
        feedback_dt_factor=donor.get("feedback_dt_factor", 1.),
        start_s=donor["start_s"],
        end_s=donor["end_s"],
        common_steps=together,
        source=donor["source"],
        files_sha256=donor["files_sha256"],
        donor=branch(donor, donor_key),
        corrected=branch(corrected, corr_key),
    )
    if "initial_gas_area_m2" in donor:
        result["initial_gas_area_m2"] = donor["initial_gas_area_m2"]
        result["exact_disc"] = donor.get("exact_disc",False)
    if together:
        difference = "phase_difference" if phase else "momentum_difference"
        hist = donor["paired_history"]
        times = [f["time_s"] for f in hist]
        h = 0.5 / donor["cpd"]

        def first(values):
            return entry_bracket(
                times, next((i for i, m in enumerate(values) if m), None)
            )

        events = []
        for threshold in (0.1, 0.5):
            a, b = (threshold_series(hist, k, threshold) for k in (donor_key, corr_key))
            for side in ("left", "right"):
                pairs = [
                    (
                        x["satellites"][side]["numerical"],
                        y["satellites"][side]["numerical"],
                    )
                    for x, y in zip(a, b)
                ]
                events.append(
                    dict(
                        side=side,
                        threshold=threshold,
                        first_presence_disagreement_s=first(
                            (x is None) != (y is None) for x, y in pairs
                        ),
                        first_area_difference_one_cell_s=first(
                            x is not None
                            and y is not None
                            and abs(x["area_m2"] - y["area_m2"]) >= h * h
                            for x, y in pairs
                        ),
                        first_centroid_difference_one_cell_s=first(
                            x is not None
                            and y is not None
                            and (x["centroid_x_m"] - y["centroid_x_m"]) ** 2
                            + (x["centroid_y_m"] - y["centroid_y_m"]) ** 2
                            >= h * h
                            for x, y in pairs
                        ),
                    )
                )
        result.update(
            events=events,
            first_full_area_difference_one_cell_s=first(
                f[difference]["area_l1_m2"] >= h * h for f in hist
            ),
            field_history=[
                dict(time_s=f["time_s"], **f[difference]) for f in hist
            ],
        )
    if donor.get("phase_subcycles", 1) != 1:
        result["phase_subcycles"] = donor["phase_subcycles"]
    if donor.get("affine_component"):
        result["affine_component"] = donor["affine_component"]
    if donor.get("affine_phase_velocity"):
        result["affine_phase_velocity"] = True
    if donor.get("compare_reconstructed_transport"):
        result["compare_reconstructed_transport"] = True
    if donor.get("uniform_residual"):
        result["uniform_residual"] = True
    if donor.get("transport_donor_moment"):
        result["transport_donor_moment"] = True
    if phase:
        if donor.get("reference_holdout") is not None:
            result["reference_holdout"] = donor["reference_holdout"]
        result["phase_curvature"] = donor.get("phase_curvature","height_facet")
        result["native_plic"] = result.pop("donor")
        result["phase_moments"] = result.pop("corrected")
        if "trajectory_interval_s" in donor["methods"][donor_key]:
            result["trajectory_interval_s"] = donor["methods"][donor_key]["trajectory_interval_s"]
        if "trajectory_errors" in donor["methods"][donor_key]:
            result["native_plic"]["trajectory_errors"] = donor["methods"][donor_key]["trajectory_errors"]
            result["phase_moments"]["trajectory_errors"] = donor["methods"][corr_key]["trajectory_errors"]
        if "reference_envelope" in donor["methods"][donor_key]:
            result["native_plic"]["reference_envelope"] = donor["methods"][donor_key]["reference_envelope"]
            result["phase_moments"]["reference_envelope"] = donor["methods"][corr_key]["reference_envelope"]
        extra_methods = []
        if donor.get("compare_reconstructed_transport"):
            extra_methods.append("reconstructed_moments")
        if donor.get("reconstruction_weight") is not None or donor.get("donor_relaxation_time_s") is not None:
            extra_methods.append("blended_moments")
            result["reconstruction_weight"] = donor.get("reconstruction_weight")
            result["donor_relaxation_time_s"] = donor.get("donor_relaxation_time_s")
        if donor.get("donor_volume_fit"):
            extra_methods.append("volume_fit_moments")
            result["donor_volume_fit"] = donor["donor_volume_fit"]
        for key in extra_methods:
            result[key] = branch(donor, key)
            for metric in ("trajectory_errors", "reference_envelope"):
                if metric in donor["methods"][key]:
                    result[key][metric] = donor["methods"][key][metric]
        result["material_transport"] = donor.get("material_transport", False)
        result["throughflow"] = donor.get("throughflow", False)
    elif donor.get("material_transport"):
        result["material_fct"] = result.pop("corrected")
        result["bounded_fct"] = result.pop("donor")
    elif donor.get("throughflow"):
        result["bounded_fct"] = result.pop("corrected")
        result["unsplit_fct"] = result.pop("donor")
    elif donor.get("multidimensional"):
        control = "axis_corrected" if donor["corrected_momentum"] else "donor"
        result["unsplit_fct"] = result.pop("corrected")
        result[control] = result.pop("donor")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="joint run, or independent donor run")
    parser.add_argument(
        "corrected", nargs="?", type=Path, help="independent corrected run"
    )
    parser.add_argument("--reference-directory",type=Path,help="recalculate phase trajectory errors from recorded observations and matching source files")
    parser.add_argument("--trajectory-start", type=float, help="start time for re-integrating recorded phase observations")
    parser.add_argument("--trajectory-end", type=float, help="end time for re-integrating recorded phase observations")
    args = parser.parse_args()
    if (args.trajectory_start is not None or args.trajectory_end is not None) and not args.reference_directory:
        parser.error("trajectory bounds require --reference-directory")
    data = json.loads(args.run.read_text())
    other = json.loads(args.corrected.read_text()) if args.corrected else None
    if args.reference_directory:
        if not data.get("paired_phase") or other is not None:
            parser.error("--reference-directory requires one paired phase run")
        if __package__:
            from .verify_hysing_featflow import records, summarize_phase_trajectories
        else:
            from verify_hysing_featflow import records, summarize_phase_trajectories
        original = list(records(args.reference_directory, 2))
        if {g:hashes for g,_,_,hashes in original} != data["files_sha256"]:
            parser.error("trajectory reference digests differ from the archived run")
        histories = {g:history for g,history,_,_ in original}
        data["reference_holdout"] = summarize_phase_trajectories(data["methods"],data["paired_history"],histories, trajectory_start=args.trajectory_start, trajectory_end=args.trajectory_end)
    print(json.dumps(compare(data, other), indent=2, allow_nan=False))
