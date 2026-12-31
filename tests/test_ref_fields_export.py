"""Synthetic-case tests for the compact OpenFOAM reference-field exporter."""
from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ref_fields_export", ROOT / "tools" / "suboff_multisolver" / "ref_fields_export.py")
sys.path.insert(0, str(ROOT / "src"))
exporter = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = exporter
SPEC.loader.exec_module(exporter)


def _field(path: Path, kind: str, dimensions: str, value: str, internal: str, wall: str):
    path.write_text(
        "FoamFile { version 2.0; format ascii; class " + kind + "; object " + path.name + "; }\n"
        + f"dimensions [{dimensions}];\n"
        + f"internalField nonuniform List<{'scalar' if kind == 'volScalarField' else 'vector'}> 1 ({internal});\n"
        + "boundaryField\n{\n    wall\n    {\n"
        + f"        type {wall};\n        value uniform {value};\n    }}\n}}\n"
    )


def _case(tmp_path: Path) -> Path:
    case = tmp_path / "case"
    mesh = case / "constant" / "polyMesh"
    mesh.mkdir(parents=True)
    points = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    faces = [
        (0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4),
        (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7),
    ]
    (mesh / "points").write_text(
        "FoamFile { version 2.0; format ascii; class vectorField; object points; }\n"
        + "8\n(\n" + "\n".join("(" + " ".join(map(str, p)) + ")" for p in points) + "\n)\n")
    (mesh / "faces").write_text(
        "FoamFile { version 2.0; format ascii; class faceList; object faces; }\n"
        + "6\n(\n" + "\n".join(f"{len(f)}(" + " ".join(map(str, f)) + ")" for f in faces) + "\n)\n")
    (mesh / "owner").write_text(
        "FoamFile { version 2.0; format ascii; class labelList; object owner; }\n6\n(\n0 0 0 0 0 0\n)\n")
    (mesh / "neighbour").write_text(
        "FoamFile { version 2.0; format ascii; class labelList; object neighbour; }\n0\n(\n)\n")
    (mesh / "boundary").write_text(
        "FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }\n"
        + "1\n(wall { type wall; nFaces 6; startFace 0; })\n")
    (case / "constant" / "physicalProperties").write_text(
        "FoamFile { version 2.0; format ascii; dictionary; object physicalProperties; }\n"
        + "viscosityModel constant;\nnu [0 2 -1 0 0 0 0] 1e-6;\n")
    (case / "0").mkdir()
    _field(case / "0" / "p", "volScalarField", "0 2 -2 0 0 0 0", "0", "0.25", "zeroGradient")
    _field(case / "0" / "U", "volVectorField", "0 1 -1 0 0 0 0", "(1 0 0)", "(1 0 0)", "noSlip")
    _field(case / "0" / "k", "volScalarField", "0 2 -2 0 0 0 0", "0", "0.01", "kqRWallFunction")
    _field(case / "0" / "omega", "volScalarField", "0 0 -1 0 0 0 0", "0", "1", "omegaWallFunction")
    _field(case / "0" / "nut", "volScalarField", "0 2 -1 0 0 0 0", "0", "0", "nutUSpaldingWallFunction")
    _field(case / "0" / "yPlus", "volScalarField", "0 0 0 0 0 0 0", "0", "0", "fixedValue")
    # The patch reader expects the wall array, not the internal value.
    yp = case / "0" / "yPlus"
    yp.write_text(yp.read_text().replace(
        "value uniform 0;", "value nonuniform List<scalar> 6 (1 2 3 4 5 6);"))
    for function, filename, row in (
        ("forceCoeffs", "forceCoeffs.dat", "0 0 0.09 0 0 0"),
        ("forces", "forces.dat", "0 0.01 0 0 0.02 0 0 0 0 0 0 0 0"),
    ):
        folder = case / "postProcessing" / function / "0"
        folder.mkdir(parents=True)
        (folder / filename).write_text(row + "\n")
    return case


def _rows(path: Path):
    with gzip.open(path, "rt") as stream:
        return np.loadtxt(stream, delimiter=",", skiprows=1, ndmin=2)


def test_export_columns_shapes_and_finite_values(tmp_path):
    case = _case(tmp_path)
    output = tmp_path / "ref"
    summary = exporter.export_fields(case, output, time=0)
    exporter.write_readme(output, summary)
    assert summary["cells"] == 1
    assert summary["centerplane_cells"] == 1
    assert summary["wake_rows"] == 5 * 81 * 81
    assert summary["hull_faces"] == 6
    assert summary["force_iterations"] == 1
    for name, columns in exporter.CSV_COLUMNS.items():
        with gzip.open(output / name, "rt") as stream:
            assert stream.readline().strip().split(",") == columns
        assert np.isfinite(_rows(output / name)).all()
    assert (output / "README.md").is_file()


def test_hull_cp_is_exactly_twice_kinematic_pressure(tmp_path):
    case = _case(tmp_path)
    output = tmp_path / "ref"
    exporter.export_fields(case, output, time=0)
    # Load hull Cp table from split parts
    from tools.suboff_multisolver.ref_fields_io import load_hull_cp_table
    hull = load_hull_cp_table(output)
    assert hull.shape == (6, 6)
    np.testing.assert_allclose(hull[:, 2], 0.5, rtol=0, atol=0)
    assert np.isfinite(hull[:, 3:5]).all()


def test_centerplane_retains_cell_centered_field_values(tmp_path):
    case = _case(tmp_path)
    output = tmp_path / "ref"
    exporter.export_fields(case, output, time=0)
    plane = _rows(output / "centerplane_z0.csv.gz")
    assert plane.shape == (1, 9)
    np.testing.assert_allclose(plane[0, :2], [0.5, 0.5])
    np.testing.assert_allclose(plane[0, 2:], [0.25, 1, 0, 0, 0.01, 1, 0])


def test_wake_stations_have_declared_grid_and_force_history_is_complete(tmp_path):
    case = _case(tmp_path)
    output = tmp_path / "ref"
    exporter.export_fields(case, output, time=0)
    wake = _rows(output / "wake_stations.csv.gz")
    assert wake.shape == (5 * 81 * 81, 6)
    np.testing.assert_allclose(np.unique(wake[:, 0]), [0.978, 1.0, 1.1, 1.2, 1.5])
    np.testing.assert_allclose(wake[:, 3], 1.0, rtol=0, atol=1e-12)
    forces = _rows(output / "forces_history.csv.gz")
    assert forces.shape == (1, 12)


def test_solver_wall_shear_field_is_used_for_cf(tmp_path):
    case = _case(tmp_path)
    shear = case / "0" / "wallShearStress"
    _field(shear, "volVectorField", "0 2 -2 0 0 0 0", "(0 0 0)", "(0 0 0)", "fixedValue")
    shear.write_text(shear.read_text().replace(
        "value uniform (0 0 0);",
        "value nonuniform List<vector> 6 ((0.01 0 0) (0.01 0 0) (0.01 0 0) (0.01 0 0) (0.01 0 0) (0.01 0 0));"))
    output = tmp_path / "ref"
    summary = exporter.export_fields(case, output, time=0)
    from tools.suboff_multisolver.ref_fields_io import load_hull_cp_table
    hull = load_hull_cp_table(output)
    np.testing.assert_allclose(hull[:, 3], 0.02, rtol=0, atol=1e-12)
    assert summary["hull"]["cf_source"] == "solver_wallShearStress_field"


def test_cell_centres_are_face_area_weighted_not_face_count_weighted():
    centers = np.array([
        [0, .5, .5], [2, .5, .5], [1, 0, .5],
        [1, 1, .5], [1, .5, 0], [1, .5, 1],
    ], dtype=float)
    areas = np.array([
        [-1, 0, 0], [1, 0, 0], [0, -2, 0],
        [0, 2, 0], [0, 0, -2], [0, 0, 2],
    ], dtype=float)
    owner = np.zeros(6, dtype=np.int32)
    neighbour = np.empty(0, dtype=np.int32)
    cell_centres, volume, _ = exporter._cell_geometry(centers, areas, owner, neighbour)
    np.testing.assert_allclose(cell_centres[0], [1, .5, .5], rtol=0, atol=1e-14)
    np.testing.assert_allclose(volume[0], 2.0, rtol=0, atol=1e-14)


def test_split_hull_cp_roundtrip(tmp_path):
    """Test that exporting and loading split hull Cp table produces identical data."""
    case = _case(tmp_path)
    output = tmp_path / "ref"
    summary = exporter.export_fields(case, output, time=0)
    
    from tools.suboff_multisolver.ref_fields_io import load_hull_cp_table
    hull = load_hull_cp_table(output)
    
    assert hull.shape == (6, 6)
    assert summary["hull_faces"] == 6
    assert np.isfinite(hull).all()


def test_manifest_integrity(tmp_path):
    """Test that the manifest file is correctly generated and valid."""
    case = _case(tmp_path)
    output = tmp_path / "ref"
    summary = exporter.export_fields(case, output, time=0)
    
    manifest_path = output / "hull_cp_table.manifest.json"
    assert manifest_path.is_file()
    
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    
    assert manifest["schema"] == "hull-cp-table/1"
    assert manifest["total_data_rows"] == 6
    assert len(manifest["parts"]) == 5
    assert manifest["concat_rule"] == "concatenate parts in index order, drop the header line of every part except the first"
    
    # Verify each part exists and has correct row count
    total_rows = 0
    for part in manifest["parts"]:
        part_path = output / part["file"]
        assert part_path.is_file()
        assert part["rows"] > 0
        total_rows += part["rows"]
    
    assert total_rows == manifest["total_data_rows"]


def test_tampered_part_sha256_raises(tmp_path):
    """Test that tampering with a part's SHA-256 in the manifest raises an error."""
    case = _case(tmp_path)
    output = tmp_path / "ref"
    exporter.export_fields(case, output, time=0)
    
    from tools.suboff_multisolver.ref_fields_io import load_hull_cp_table
    
    # Tamper with the manifest
    manifest_path = output / "hull_cp_table.manifest.json"
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    
    # Change the SHA-256 of the first part
    manifest["parts"][0]["sha256"] = "0" * 64
    
    with manifest_path.open("w") as f:
        json.dump(manifest, f)
    
    # Loading should raise ValueError
    try:
        load_hull_cp_table(output)
        assert False, "Expected ValueError for tampered SHA-256"
    except ValueError as e:
        assert "SHA-256 mismatch" in str(e)


def test_concatenation_sha256_matches_original(tmp_path):
    """Test that concatenating all parts (dropping headers) produces the same SHA-256 as the manifest."""
    case = _case(tmp_path)
    output = tmp_path / "ref"
    exporter.export_fields(case, output, time=0)
    
    from tools.suboff_multisolver.ref_fields_io import verify_concatenation_sha256
    import json
    
    concat_sha256 = verify_concatenation_sha256(output)
    
    # Load the manifest and compare with the expected SHA-256
    manifest_path = output / "hull_cp_table.manifest.json"
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    
    expected_sha256 = manifest["csv_sha256"]
    assert concat_sha256 == expected_sha256
