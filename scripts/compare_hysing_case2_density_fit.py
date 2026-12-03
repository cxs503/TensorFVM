"""Compare ordinary density conversion for relative momentum and slip-fit regularization."""
import argparse
import json
from pathlib import Path
from scripts.compare_hysing_shape_units import summarize


def measure(directory, reference, *, resolution=False):
    rows = []
    grids = (8, 12, 16, 24) if resolution else (8, 16)
    modes = [("original", False, 0.), ("relative", True, 0.)]
    if not resolution:
        modes.extend([("original_fit", False, .03), ("relative_fit", True, .03)])
    for n in grids:
        for mode, relative, floor in modes:
            file = ("conventional_density_case2.json" if mode=="original" and n in (8, 16) else
                    f"case2_density_{n}_{mode}.json")
            report = json.loads((directory/file).read_text())
            row = next(r for r in report["runs"] if r["cells_per_diameter"]==n)
            scales = row["unit_scales"]
            if (row["case"]!=2 or row["time_s"]!=3. or not report["material_momentum"] or
                    (scales["length_m"],scales["velocity_m_s"],scales["density_kg_m3"])!=(1.,1.,1000.) or
                    report.get("relative_material_momentum",False)!=relative or
                    report.get("material_fraction_rms_floor",0.)!=floor):
                raise ValueError("unexpected physical case, unit conversion or slip model")
            comparisons = summarize(report,reference,include_failed=True)["runs"]
            result = next(r for r in comparisons if r["cpd"]==n)
            rows.append(dict(cells=n,mode=mode,steps=row["steps"],passed=row["passed"],
                             first_step_mismatch=row["first_stable_step_mismatch"],
                             errors=row["max_conversion_errors"],crossings=row["first_field_crossings"],
                             speed_minus_reference_m_s={g:v["observables"]["rise_velocity"]["si_minus_reference"]
                                                       for g,v in result["groups"].items()}))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("--check-against",type=Path)
    p.add_argument("--resolution", action="store_true",
                   help="compare original and relative momentum without a fit floor on four grids")
    a=p.parse_args()
    rows=measure(a.directory,a.reference,resolution=a.resolution)
    if a.check_against and rows!=json.loads(a.check_against.read_text()):
        raise ValueError("archived comparison differs")
    print(json.dumps(rows,indent=2,allow_nan=False))
