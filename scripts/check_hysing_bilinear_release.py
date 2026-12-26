"""Check mixed-moment disk observations against the archived closed-box impulse."""
import argparse
import json
from pathlib import Path

if __package__:
    from .check_hysing_centroid_feedback import ARCHIVE, compare
else:
    from check_hysing_centroid_feedback import ARCHIVE, compare


def check(runs):
    folder = ARCHIVE.parent
    expected = json.loads((folder / "bilinear_disk_release.json").read_text())
    compare(runs, expected)
    controls = json.loads((folder / "initial_buoyancy.json").read_text())
    for run in runs:
        original = next(r for r in controls if (r["case"], r["width_diameters"]) == (run["case"], 2))
        compare(run["potential_refinement"], original["potential_refinement"])
        for row, previous in zip(run["finite_volume"], original["finite_volume"], strict=True):
            assert row["cells_per_diameter"] == previous["cells_per_diameter"]
            assert row["max_fraction_change"] == 0.
            for name in ("cell_centre", "youngs"):
                compare(row["gas_acceleration_m_s2"][name], previous["gas_acceleration_m_s2"][name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    check(json.loads(parser.parse_args().run.read_text()))
