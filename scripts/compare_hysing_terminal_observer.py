"""Apply raw and production circularity observers to the same three terminal polygons."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, contour_area, observe, records
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics


def controls(root, case, n):
    h = 0.5 / n
    result = {}
    for name, table, outlines, hashes in records(root, case):
        gas = cell_fractions(outlines, 2 * n, 4 * n, h, h)
        area = sum(contour_area(line) for line in outlines)
        perimeter = sum(
            np.linalg.norm(np.roll(line, -1, axis=0) - line, axis=1).sum()
            for line in map(np.asarray, outlines)
        )
        native = 2.0 * math.sqrt(math.pi * area) / perimeter
        liquid = 1.0 - gas
        raw = observe(liquid, h, h)["circularity"]
        production = bubble_metrics(liquid, h, h)["circularity"]
        scaled = bubble_metrics(liquid, h / 2.0**48, h / 2.0**48)["circularity"]
        if scaled != production:
            raise ValueError(
                "dimensionless circularity changed with the binary length scale"
            )
        if not math.isclose(
            float(gas.sum()) * h * h, area, abs_tol=1.0e-12, rel_tol=0.0
        ):
            raise ValueError("reference polygon area differs after cell integration")
        result[name] = dict(
            files_sha256=hashes,
            polygon=native,
            raw_half_fraction=raw,
            production=production,
            production_at_length_unit_2pow48_m=scaled,
            published=float(np.interp(3.0, table[:, 0], table[:, 2])),
        )
    return result


def measure(root, histories):
    cached = {}
    runs = []
    for row in histories:
        case, n = row["case"], row["cpd"]
        if row["time_s"][-1] != 3.0:
            raise ValueError("terminal polygons require a 3 s endpoint")
        if (case, n) not in cached:
            cached[case, n] = controls(root, case, n)
        solver = row["observations"][-1]["circularity"]
        groups = {}
        for name, data in cached[case, n].items():
            if data["files_sha256"] != row["files_sha256"][name]:
                raise ValueError("reference digests differ from the trajectory")
            matched = solver - data["production"]
            sampling = data["production"] - data["polygon"]
            source = data["polygon"] - data["published"]
            signed = row["errors"][name]["circularity"]["terminal_signed"]
            if not math.isclose(
                matched + sampling + source, signed, abs_tol=1.0e-12, rel_tol=0.0
            ):
                raise ValueError("terminal circularity terms do not close")
            groups[name] = dict(
                **data,
                solver=solver,
                matched_difference=matched,
                production_minus_polygon=sampling,
                polygon_minus_published=source,
                solver_minus_published=signed,
            )
        runs.append(
            dict(
                case=case,
                cpd=n,
                pressure_link_width=row["pressure_link_width"],
                curvature=row.get("curvature", "height_parabola"),
                mirrored_half=row.get("mirrored_half", False),
                groups=groups,
            )
        )
    return dict(source=SOURCE, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("histories", type=Path, nargs="+")
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure(
        args.reference, [r for f in args.histories for r in json.loads(f.read_text())]
    )
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
