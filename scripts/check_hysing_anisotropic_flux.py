"""Check polygon controls and native Hysing face-flux results against the archived baselines."""
import argparse
import json
import math
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"


def check(native, planes, shears):
    baseline = json.loads((ARTIFACTS / "centroid_band_face_flux.json").read_text())["native_fluxes"]
    baseline = [*baseline, json.loads((ARTIFACTS / "centroid_flux_and_rise64.json").read_text())["native_flux"]]
    assert len(planes["runs"]) == 4 and planes["opposed_faces_per_axis"] == 98
    assert all(r["faces"] == 192 for r in planes["runs"])
    assert len(shears) == 48
    for row in [*planes["runs"], *shears]:
        assert all(abs(value) < 5e-13 for key, value in row.items() if "error" in key)
    assert [r["cpd"] for r in native] == [16, 32, 64]
    archive = json.loads((ARTIFACTS / "anisotropic_centroid_flux.json").read_text())["native"]
    for trial, original, recorded in zip(native, baseline, archive, strict=True):
        assert trial["source"] == original["source"] and trial["velocity_time_s"] == original["velocity_time_s"]
        assert math.isclose(trial["trial_dt_s"], original["trial_dt_s"], rel_tol=1e-11)
        assert trial["groups"].keys() == original["groups"].keys()
        for group, data in trial["groups"].items():
            previous = original["groups"][group]
            assert data["files_sha256"] == previous["files_sha256"]
            controls = [r for r in data["runs"] if r["method"] != "anisotropic_bands"]
            assert len(controls) == len(previous["runs"])
            for row, old in zip(controls, previous["runs"]):
                assert (row["method"], row["axis"], row["sign"]) == (old["method"], old["axis"], old["sign"])
                for key in ("mixed_area_l1_m2", "native_mixed_transfer_m2", "max_cell_area_error"):
                    assert math.isclose(row[key], old[key], rel_tol=1e-10, abs_tol=1e-14)
                for x, y in zip(row["mixed_donor_moment_l1_m3"], old["mixed_donor_moment_l1_m3"], strict=True):
                    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-14)
            weighted = [r for r in data["runs"] if r["method"] == "anisotropic_bands"]
            assert {(r["axis"], r["sign"]) for r in weighted} == {(a, s) for a in (0, 1) for s in ("positive", "negative")}
            assert len(weighted) == 4
            expected = {(r["axis"], r["sign"]): r for r in recorded["groups"][group]["runs"] if r["method"] == "anisotropic_bands"}
            for r in weighted:
                target = expected[r["axis"], r["sign"]]
                for key in ("mixed_area_l1_m2", "mixed_donor_moment_l1_m3"):
                    values = [r[key]] if key == "mixed_area_l1_m2" else r[key]
                    reference = [target[key]] if key == "mixed_area_l1_m2" else target[key]
                    assert all(math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-15) for x, y in zip(values, reference, strict=True))
                assert all(math.isfinite(x) and x >= 0 for x in [r["mixed_area_l1_m2"], *r["mixed_donor_moment_l1_m3"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("planes", type=Path)
    parser.add_argument("shears", type=Path)
    args = parser.parse_args()
    check(*(json.loads(path.read_text()) for path in (args.native, args.planes, args.shears)))
