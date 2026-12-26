"""Compare fitted and transported slip in matched Case 2 trajectories and unit checks."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_parallel_evolution import summarize


def measure(directory, reference):
    base = json.loads((directory / "case2_parallel_pressure_evolution.json").read_text())
    histories, units = [], []
    for n in (8,16):
        history, = json.loads((directory / f"advected_slip_half_{n}.json").read_text())
        audit = json.loads((directory / f"advected_slip_units_{n}_3.json").read_text())
        run, = audit["runs"]
        if not (history["case"] == run["case"] == 2 and history["cpd"] == run["cells_per_diameter"] == n
                and history["time_s"][-1] == run["time_s"] == 3. and history["mirrored_half"]
                and history["pressure_link_width"] == audit["pressure_link_width"] == 1.
                and history["advect_material_slip"] and audit["advect_material_slip"]
                and history["pressure_parallel_paths"] and audit["pressure_parallel_paths"]
                and not audit.get("symmetry_half_domain",False) and run["unit_scales"] ==
                dict(length_m=1., velocity_m_s=1., density_kg_m3=1000.)):
            raise ValueError("inconsistent Hysing setup in slip archives")
        histories.append(history)
        units.append(run)
    advanced = summarize(histories, units, reference)
    if advanced["reference_hashes"] != base["reference_hashes"]:
        raise ValueError("reference checksums differ across closures")
    fitted = [r for r in base["rows"] if r["parallel"]]
    if [r["cells"] for r in fitted] != [8,16]:
        raise ValueError("missing fitted-slip comparison")
    return dict(source=advanced["source"], reference_hashes=advanced["reference_hashes"],
                fitted_slip=fitted, transported_slip=advanced["rows"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    report = measure(args.directory,args.reference)
    if args.check_against:
        compare(report,json.loads(args.check_against.read_text()))
    print(json.dumps(report,indent=2,allow_nan=False))
