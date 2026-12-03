"""Isolate the ordinary velocity and density unit conversions on 3 s Hysing cases."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_shape_units import summarize


def measure(directory, reference):
    baseline = json.loads((directory/"dyadic_terminal_references.json").read_text())
    anchors = {(r["case"], r["cpd"]): r for r in baseline["runs"]}
    result = []
    for name, expected in [("velocity", (1.,.7,1.)), ("density", (1.,1.,1000.)),
                           ("combined", (.5,.7,1000.))]:
        for case in (1, 2):
            pair = json.loads((directory/f"conventional_{name}_case{case}.json").read_text())
            external = summarize(pair, reference, include_failed=True)
            for row, physical in zip(pair["runs"], external["runs"], strict=True):
                n = row["cells_per_diameter"]
                anchor = anchors[case, n]
                scales = row["unit_scales"]
                if (row["case"] != case or row["time_s"] != 3. or
                        tuple(scales[k] for k in ("length_m","velocity_m_s","density_kg_m3")) != expected):
                    raise ValueError("unexpected physical endpoint or base values")
                compare(physical["groups"], anchor["groups"])
                result.append(dict(component=name, case=case, cpd=n, steps=row["steps"],
                                   scales=scales, passed=row["passed"], max_errors=row["max_conversion_errors"],
                                   first_field_crossings=row["first_field_crossings"],
                                   si_speed_minus_reference_m_s={
                                       g: data["observables"]["rise_velocity"]["si_minus_reference"]
                                       for g,data in physical["groups"].items()}))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive_directory", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    data = measure(args.archive_directory, args.reference)
    if args.check_against:
        compare(data, json.loads(args.check_against.read_text()))
    print(json.dumps(data, indent=2, allow_nan=False))
