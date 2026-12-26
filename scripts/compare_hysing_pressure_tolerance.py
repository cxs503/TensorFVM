"""Compare the same Hysing breakup experiment at two pressure stopping tolerances."""
import argparse
import json
from pathlib import Path


def controls(run):
    # Older reference runs predate these opt-in pressure and transport comparisons.
    defaults = dict(compare_facet_gravity=False, compare_viscous_sdirk2=False, reconstruction_weight=None,
                    donor_volume_fit=None, feedback_dt_factor=1., donor_relaxation_time_s=None)
    outputs = {"methods", "steps", "paired_history", "reference_holdout", "feedback_pressure_rtol"}
    return {**defaults, **{name: value for name, value in run.items() if name not in outputs}}


def compare(standard, tight):
    if controls(standard) != controls(tight):
        raise ValueError("both runs must share the grid, physical controls and reference files")
    key = "feedback_pressure_rtol"
    tolerances = [run.get(key, 1e-10) for run in (standard, tight)]
    if tolerances[0] <= tolerances[1]:
        raise ValueError("the second run must use a tighter pressure tolerance")
    if standard["paired_history"][0] != tight["paired_history"][0]:
        raise ValueError("the initial observations must agree")
    observations = []
    for run, tolerance in zip((standard, tight), tolerances):
        history = run["paired_history"]
        times = [frame["time_s"] for frame in history]
        if (len(history) != run["steps"]+1 or times[0] != 2. or times[-1] != 3.
                or any(b <= a for a,b in zip(times, times[1:]))):
            raise ValueError("a complete 2–3 s accepted history is required")
        methods = {}
        for name in ("plic_donor", "moments", "reconstructed_moments"):
            method = run["methods"][name]
            areas = [frame["bubble"][name]["area_m2"] for frame in history]
            methods[name] = dict(peak_area_drift_m2=max(abs(a-areas[0]) for a in areas),
                                 peak_divergence_s_inv=method["peak_divergence_per_s"],
                                 speed_envelope_rms_m_s=method["reference_envelope"]["rise_velocity_m_s"]["outside_rms"],
                                 terminal_l1_m2={g:r["area_l1_m2"] for g,r in method["errors"].items()})
        observations.append(dict(pressure_rtol=tolerance, steps=run["steps"], methods=methods))
    return dict(cells_per_diameter=standard["cpd"], start_s=2., end_s=3., source=standard["source"],
                files_sha256=standard["files_sha256"], runs=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard", type=Path)
    parser.add_argument("tight", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.standard.read_text()), json.loads(args.tight.read_text())),
                     indent=2, allow_nan=False))
