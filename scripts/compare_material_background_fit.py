"""Assess the affine-background fit on moving contacts and external Hysing data."""
import argparse
import json
from pathlib import Path
from scripts.compare_hysing_shape_units import summarize
from scripts.verify_dual_moving_contact import run


def contacts():
    rows = []
    for n in (24,48):
        for angle in (31,57):
            for component in (0,1):
                for linear in (False,True):
                    args = n,angle,1000.,component
                    pair = [run(*args,linear=linear,affine_background=use)["methods"]["material"]
                            for use in (False,True)]
                    rows.append(dict(cells=n,angle=angle,component=component,affine_marker=linear,
                                     original=pair[0],background_fit=pair[1]))
    return rows


def coupled(directory, reference):
    controls = json.loads((directory/"conventional_unit_components.json").read_text())
    rows = []
    for n in (8,16):
        for name in ("density","velocity","combined"):
            original = next(r for r in controls if (r["case"],r["cpd"],r["component"]) == (1,n,name))
            report = json.loads((directory/f"affine_slip_{n}_{name}.json").read_text())
            row, = report["runs"]
            if (not report["material_affine_background"] or row["time_s"] != 3. or row["case"] != 1 or
                    row["cells_per_diameter"] != n or row["unit_scales"] != original["scales"]):
                raise ValueError("unexpected trajectory, resolution or physical units")
            physical, = summarize(report,reference,include_failed=True)["runs"]
            rows.append(dict(cells=n, units=name, passed=row["passed"], steps=row["steps"],
                             original_errors=original["max_errors"], fitted_errors=row["max_conversion_errors"],
                             original_speed_minus_reference_m_s=original["si_speed_minus_reference_m_s"],
                             fitted_speed_minus_reference_m_s={g:v["observables"]["rise_velocity"]["si_minus_reference"]
                                                               for g,v in physical["groups"].items()}))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="kind",required=True)
    sub.add_parser("contacts")
    full=sub.add_parser("hysing")
    full.add_argument("directory",type=Path)
    full.add_argument("reference",type=Path)
    args=p.parse_args()
    rows=contacts() if args.kind=="contacts" else coupled(args.directory,args.reference)
    print(json.dumps(rows,indent=2,allow_nan=False))
