"""Compare a reproduced angular sweep with the archived two-component histories."""
import argparse
import json
import math
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rotated_capillary_modes.json"


def close(value, reference):
    if not math.isclose(value, reference, rel_tol=2e-7, abs_tol=2e-9):
        raise ValueError(f"{value} differs from {reference}")


def check(rows):
    expected = json.loads(ARCHIVE.read_text())
    key = lambda r: (r["cells_per_diameter"], r["angle_deg"])
    if sorted(map(key, rows)) != sorted(map(key, expected)):
        raise ValueError("Incomplete or duplicate angular sweep")
    for r, baseline in zip(sorted(rows, key=key), sorted(expected, key=key)):
        period = 2 * math.pi * math.sqrt((r["density_inside_kg_m3"] + r["density_outside_kg_m3"])
                                         * r["radius_m"]**3 / (6 * r["sigma_N_m"]))
        close(r["analytic_period_s"], period)
        close(r["sample_step_s"], period / 24)
        close(r["exact_initial_quadrupole"], math.tanh(2 * r["log_axis_stretch"]))
        for field in ("initial_quadrupole", "initial_cross_quadrupole", "relative_mass_drift"):
            close(r[field], baseline[field])
        for field in ("normalized_quadrupole", "normalized_cross_quadrupole", "first_cycle_crossings_s"):
            if len(r[field]) != len(baseline[field]):
                raise ValueError(f"Incorrect length for {field}")
            for sample, reference in zip(r[field], baseline[field]):
                close(sample, reference)
        aligned = r["normalized_quadrupole"]
        rms = math.sqrt(sum((q - math.cos(2 * math.pi * i / 24))**2 for i, q in enumerate(aligned, 1)) / 24)
        close(r["rms_vs_linear"], rms)
        crossings = r["first_cycle_crossings_s"]
        if len(crossings) == 2:
            measured = 2 * (crossings[1] - crossings[0])
            close(r["measured_period_s"], measured)
            close(r["period_relative_error"], measured / period - 1)
        elif r["measured_period_s"] is not None or r["period_relative_error"] is not None:
            raise ValueError("Incomplete or ambiguous cycle has a reported period")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    check([row for path in args.files for row in json.loads(path.read_text())])
    print("Verified both components, crossings and linear reference for six oscillations.")
