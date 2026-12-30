import csv
import gzip
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "suboff_multisolver"))
from cp_taps_extract import (  # noqa: E402
    WALL_COLUMNS, project_taps, read_hull_wall, read_taps,
)
from tensorfvm.suboff_geometry import radius  # noqa: E402


def wall_row(face_id, target, cp, yplus=40.0):
    a = target + np.array([-0.001, 0.0, 0.0])
    b = target + np.array([0.001, 0.0, 0.0])
    c = target + np.array([0.0, 0.001, 0.0])
    area = 0.5*np.linalg.norm(np.cross(b-a, c-a))
    return dict(face_id=face_id, tri_id=0, x0=a[0], y0=a[1], z0=a[2],
                x1=b[0], y1=b[1], z1=b[2], x2=c[0], y2=c[1], z2=c[2],
                Cp=cp, yplus=yplus, area_L2=area)


def write_wall(path, rows):
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(WALL_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def synthetic_taps(refs):
    xs = np.linspace(0.035, 0.978, len(refs))
    return [dict(tap_id=i+1, x_L=float(x), azimuth_deg=0.0, Cp_ref=float(cp), source_line=9+i)
            for i, (x, cp) in enumerate(zip(xs, refs))]


def synthetic_wall(path, taps, calcs):
    rows = []
    for i, (tap, cp) in enumerate(zip(taps, calcs)):
        r = float(radius(tap["x_L"]))
        rows.append(wall_row(i+1, np.array([tap["x_L"], r, 0.0]), cp, yplus=40.0+i))
    write_wall(path, rows)
    return read_hull_wall(path)


def test_synthetic_facet_projection(tmp_path):
    taps = synthetic_taps([-0.1])
    wall = synthetic_wall(tmp_path / "wall.csv.gz", taps, [-0.11])
    result = project_taps(wall, taps)
    point = result["points"][0]
    assert point["face_id"] == 1
    assert point["projection_distance_L"] == pytest.approx(0.0, abs=1e-14)
    assert point["Cp_calc"] == pytest.approx(-0.11)
    assert point["yplus"] == pytest.approx(40.0)


def test_norm_metrics_and_per_point_table(tmp_path):
    refs = np.linspace(-0.2, 0.1, 19)
    delta = np.linspace(-0.01, 0.01, 19)
    taps = synthetic_taps(refs)
    wall = synthetic_wall(tmp_path / "wall.csv.gz", taps, refs+delta)
    result = project_taps(wall, taps)
    expected = np.linalg.norm(delta)/np.linalg.norm(refs)
    assert result["metrics"]["relative_L2"] == pytest.approx(expected)
    assert result["metrics"]["absolute_RMSE"] == pytest.approx(np.sqrt(np.mean(delta**2)))
    assert result["metrics"]["max_absolute_difference"] == pytest.approx(np.max(np.abs(delta)))
    assert len(result["points"]) == 19
    assert not result["metrics"]["physical_validation_passed"]


def test_near_zero_cp_suppresses_only_relative_error(tmp_path):
    refs = np.linspace(-0.2, 0.1, 19)
    refs[0] = 0.0
    taps = synthetic_taps(refs)
    wall = synthetic_wall(tmp_path / "wall.csv.gz", taps, refs+0.005)
    result = project_taps(wall, taps)
    first = result["points"][0]
    assert first["relative_error"] is None
    assert first["abs_delta_Cp"] == pytest.approx(0.005)
    assert result["metrics"]["relative_error_suppressed_at"] == [1, 13]
    assert result["metrics"]["absolute_RMSE"] == pytest.approx(0.005)


def test_missing_tap_fails_closed(tmp_path):
    taps = synthetic_taps(np.linspace(-0.2, 0.1, 19))
    synthetic_wall(tmp_path / "wall.csv.gz", taps[:-1], np.linspace(-0.2, 0.1, 18))
    wall = read_hull_wall(tmp_path / "wall.csv.gz")
    with pytest.raises(ValueError, match="missing from hull evidence"):
        project_taps(wall, taps, max_distance=0.001)


def test_tap_table_requires_nineteen_unique_rows(tmp_path):
    path = tmp_path / "taps.csv"
    path.write_text("tap_id,x_L,azimuth_deg,Cp_ref,source_line\n1,0.1,0,-0.1,9\n")
    with pytest.raises(ValueError, match="expected 19"):
        read_taps(path)
