"""Compare fixed-width pressure rules against original Hysing trajectories and unit gates."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_polygon_consensus import measure as polygon_consensus
from scripts.verify_hysing_trajectory_spread import measure as spread


def measure(directory, reference):
    histories, units = [], []
    for n in (8,16):
        for mode in ("series","parallel"):
            h, = json.loads((directory/f"case2_pressure_{mode}{n}.json").read_text())
            audit = json.loads((directory/f"case2_pressure_units_{mode}{n}.json").read_text())
            unit, = audit["runs"]
            if (h["case"] != 2 or h["cpd"] != n or not h["mirrored_half"] or
                    h["pressure_link_width"] != 1. or h["time_s"][-1] != 3. or
                    h.get("pressure_parallel_paths",False) != (mode=="parallel")):
                raise ValueError("unexpected physics run")
            scales=unit["unit_scales"]
            if (unit["time_s"] != 3. or unit["case"] != 2 or unit["cells_per_diameter"] != n or
                    audit["pressure_link_width"] != 1. or audit.get("symmetry_half_domain",False) or
                    audit.get("pressure_parallel_paths",False) != (mode=="parallel") or
                    (scales["length_m"],scales["velocity_m_s"],scales["density_kg_m3"]) != (1.,1.,1000.)):
                raise ValueError("unexpected full-tank density conversion")
            histories.append(h)
            units.append(unit)
    return summarize(histories, units, reference)


def summarize(histories, units, reference):
    """Compare aligned histories and independent unit runs to the three reference groups."""
    consensus=polygon_consensus(reference,histories,8)
    compare(polygon_consensus(reference,histories,16),consensus)
    velocities=spread(reference,histories)["runs"]
    rows=[]
    for h,c,v,unit in zip(histories,consensus["comparisons"],velocities,units,strict=True):
        rows.append(dict(cells=h["cpd"],parallel=h.get("pressure_parallel_paths",False),
                         steps=len(h["time_s"])-1,speed_rms_to_mean_m_s=v["fields"]["rise_velocity_m_s"]["solver_to_mean_rms"],
                         terminal_speed_m_s=h["observations"][-1]["rise_velocity_m_s"],
                         speed_error_by_group_m_s={name:metrics["rise_velocity_m_s"]["terminal_signed"]
                                                   for name,metrics in h["errors"].items()},
                         skirt=c["regions"]["skirt"],unit_gate=unit["passed"],unit_errors=unit["max_conversion_errors"],
                         first_crossings=unit["first_field_crossings"]))
    return dict(source=histories[0]["source"],reference_hashes=histories[0]["files_sha256"],rows=rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("--check-against",type=Path)
    a=p.parse_args()
    result=measure(a.directory,a.reference)
    if a.check_against:
        compare(result,json.loads(a.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
