"""Compare two material momentum formulations against unit and physical controls."""
import argparse
import json
from pathlib import Path

from scripts.compare_hysing_shape_units import summarize


def measure(archive, reference):
    controls = json.loads((archive / "conventional_unit_components.json").read_text())
    rows = []
    for n in (8, 16):
        for base in ("density", "velocity", "combined"):
            baseline = next(r for r in controls if (r["case"], r["cpd"], r["component"]) == (1, n, base))
            report = json.loads((archive / f"relative_momentum_{n}_{base}.json").read_text())
            run, = report["runs"]
            if (not report["relative_material_momentum"] or run["case"] != 1 or
                    run["cells_per_diameter"] != n or run["unit_scales"] != baseline["scales"] or
                    run["time_s"] != 3. or run["steps"] != baseline["steps"]):
                raise ValueError("expected the same three-second case, scales and accepted-step count")
            physical, = summarize(report, reference, include_failed=True)["runs"]
            rows.append(dict(cells=n, unit_change=base, passed=run["passed"],
                             original_max_errors=baseline["max_errors"],
                             relative_max_errors=run["max_conversion_errors"],
                             original_speed_minus_reference_m_s=baseline["si_speed_minus_reference_m_s"],
                             relative_speed_minus_reference_m_s={
                                 g: v["observables"]["rise_velocity"]["si_minus_reference"]
                                 for g, v in physical["groups"].items()}))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    data = measure(args.archive, args.reference)
    if args.check_against and data != json.loads(args.check_against.read_text()):
        raise ValueError("comparison differs from archive")
    print(json.dumps(data, indent=2, allow_nan=False))
