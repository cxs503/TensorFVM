"""Check intervention runs against ordinary unit replays and three physical references."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def compare(directory):
    external = read(directory / "conventional_unit_components.json")
    rows = []
    for base in ("density", "velocity", "combined"):
        native = read(directory / f"conventional_{base}_case1.json")["runs"]
        for cells in (8, 16):
            anchor = next(r for r in native if r["cells_per_diameter"] == cells)
            physical = next(r for r in external if (r["case"], r["cpd"], r["component"]) == (1, cells, base))
            for mode in ("independent", "curvature", "transport", "both"):
                data = read(directory / "operator-controls" / f"{cells}-{base}-{mode}.json")
                run = data["run"]
                if (data["component"], data["mode"], run["case"], run["cells_per_diameter"]) != (base, mode, 1, cells):
                    raise ValueError("unexpected case or operator substitution")
                if mode == "independent" and run != anchor:
                    raise ValueError("instrumentation changed the original independent run")
                if (run["first_stable_step_mismatch"] is not None or run["time_s"] != 3. or
                        run["steps"] != anchor["steps"] or run["unit_scales"] != anchor["unit_scales"] or
                        data["paired_calls"] != dict(curvature=run["steps"], transport=run["steps"])):
                    raise ValueError("unmatched integration times, scales or operator evaluations")
                for key, value in run["final_observables"].items():
                    if value["si"] != anchor["final_observables"][key]["si"]:
                        raise ValueError(f"native SI {key} differs from the independent trajectory")
                speed = run["final_observables"]["rise_velocity"]
                speed_shift = speed["scaled_units"] * speed["scale_to_si"] - speed["si"]
                offsets = physical["si_speed_minus_reference_m_s"]
                rows.append(dict(component=base, cells=cells, mode=mode, steps=run["steps"],
                                 passed=run["passed"], max_errors=run["max_conversion_errors"],
                                 scaled_speed_minus_reference_m_s={g: err+speed_shift for g,err in offsets.items()}))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = compare(args.directory)
    if args.check_against and result != read(args.check_against):
        raise ValueError("operator comparison differs from archive")
    print(json.dumps(result, indent=2, allow_nan=False))
