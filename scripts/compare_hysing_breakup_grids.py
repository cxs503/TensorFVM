"""Archive matched nominal-step Hysing breakup runs and re-integrate their trajectories."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .compare_hysing_spatial_trajectories import compare
    from .hysing_restart import read_checkpoint
    from .verify_hysing_reference_grid import polygon_cell_moments
    from .verify_hysing_featflow import HISTORY_FIELDS, SOURCE, records, summarize_phase_trajectories
else:
    from compare_hysing_spatial_trajectories import compare
    from hysing_restart import read_checkpoint
    from verify_hysing_reference_grid import polygon_cell_moments
    from verify_hysing_featflow import HISTORY_FIELDS, SOURCE, records, summarize_phase_trajectories

METHODS = ("plic_donor", "moments", "reconstructed_moments")


def summarize(directory, runs):
    sources = list(records(directory, 2))
    hashes = {group: digest for group, _, _, digest in sources}
    histories = {group: table for group, table, _, _ in sources}
    start, end = 2., 3.
    archive = dict(source=SOURCE, files_sha256=hashes, start_s=start, end_s=end, grids={})
    outputs = {"cpd", "steps", "methods", "reference_holdout", "reference_fragments", "paired_history",
               "initial_gas_area_m2", "files_sha256", "source"}
    defaults = dict(compare_viscous_sdirk2=False, compare_facet_gravity=False, donor_relaxation_time_s=None,
                    reconstruction_weight=None, feedback_dt_factor=1., donor_volume_fit=None)
    for run in runs:
        cells = run["cpd"]
        controls = {**defaults, **{key: value for key, value in run.items() if key not in outputs}}
        if controls != archive.setdefault("controls", controls) or controls["feedback_dt_factor"] != 1.:
            raise ValueError("grid comparison requires matching physical controls at the nominal step")
        if cells in archive["grids"] or run["files_sha256"] != hashes or run["source"] != SOURCE:
            raise ValueError("duplicate grid or mismatched independent reference files")
        raw = run["paired_history"]
        times = [row["time_s"] for row in raw]
        if (len(times) != run["steps"] + 1 or (run["start_s"], run["end_s"]) != (start, end)
                or (times[0], times[-1]) != (start, end) or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError("a complete 2–3 s accepted history is required")
        if not math.isclose(run["initial_gas_area_m2"], math.pi * .25**2, abs_tol=1e-13, rel_tol=0.):
            raise ValueError("unexpected initial gas area")
        samples = [dict(time_s=row["time_s"], bubble={
            name: {key: row["bubble"][name][key] for key in HISTORY_FIELDS} for name in METHODS}) for row in raw]
        methods = {name: {} for name in METHODS}
        holdout = summarize_phase_trajectories(methods, samples, histories, trajectory_start=start, trajectory_end=end)
        if holdout != archive.setdefault("reference_holdout", holdout):
            raise ValueError("inconsistent reference coverage")
        for name, method in methods.items():
            original = run["methods"][name]
            # Earlier archives predate the separate above/below-envelope integrals.
            for quantity, previous in original["reference_envelope"].items():
                current = method["reference_envelope"][quantity]
                for key, value in previous.items():
                    if current[key] == value:
                        continue
                    if not isinstance(value, (float, int)) or not math.isclose(
                            current[key], value, rel_tol=1e-12, abs_tol=1e-15):
                        raise ValueError(f"{cells} {name}: {quantity} {key} differs on re-integration")
            method["terminal_area_l1_m2"] = {g: original["errors"][g]["area_l1_m2"] for g in hashes}
            method["terminal_fragments"] = original["fragments"]
            areas = [row["bubble"][name]["area_m2"] for row in samples]
            method["peak_window_area_drift_m2"] = max(abs(area - areas[0]) for area in areas)
            method["gas_area_delta_m2"] = original["gas_area_delta_m2"]
            if not math.isclose(areas[-1] - areas[0], method["gas_area_delta_m2"], abs_tol=2e-15):
                raise ValueError(f"{cells} {name}: terminal gas area change differs from accepted observations")
        archive["grids"][cells] = dict(steps=run["steps"], methods=methods, bracketing_samples=samples,
                                      reference_fragments=run["reference_fragments"])
    archive["successive_grids"] = compare(archive)["comparisons"]
    return archive


def verify_terminal_fields(directory, run, checkpoint):
    """Compare the accepted history and terminal gas fields with the scalar report."""
    state = read_checkpoint(checkpoint)
    if state is None or state["steps"] != run["steps"] or json.loads(state["history"]) != run["paired_history"]:
        raise ValueError("checkpoint must contain this run's complete accepted history")
    cells = run["cpd"]
    dx = .5 / cells
    for group, _, contours, _ in records(directory, 2):
        reference, _ = polygon_cell_moments(contours, 2*cells, 4*cells, dx, dx)
        for name in METHODS:
            fields = state["states"][name]
            if fields["alpha"].shape != reference.shape or fields["time"] != 3.:
                raise ValueError("terminal checkpoint has the wrong domain or time")
            error = float((1. - fields["alpha"] - reference).abs().sum()) * dx**2
            if not math.isclose(error, run["methods"][name]["errors"][group]["area_l1_m2"],
                                rel_tol=0., abs_tol=1e-14):
                raise ValueError(f"{name} {group}: contour error differs from terminal gas field")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="pinned FEATFLOW Case 2 data directory")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--finest-checkpoint", type=Path, help="verify terminal gas fields on the finest grid")
    args = parser.parse_args()
    runs = [json.loads(p.read_text()) for p in args.runs]
    if args.finest_checkpoint:
        verify_terminal_fields(args.directory, max(runs, key=lambda run: run["cpd"]), args.finest_checkpoint)
    print(json.dumps(summarize(args.directory, runs),
                     indent=2, allow_nan=False))
