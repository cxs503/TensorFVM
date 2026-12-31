#!/usr/bin/env python3
"""Export compact, machine-readable SUBOFF reference fields from an OpenFOAM case.

The exporter intentionally uses only ASCII OpenFOAM fields and polyMesh files.
Volume samples retain cell-centred values; plane and station coordinates are
projections of those cells, not a new CFD solution.  Wake profiles use an
8-neighbour inverse-distance interpolation on the station plane.  Hull Cp is
exactly twice the kinematic pressure used by the project's force convention.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tensorfvm.openfoam_history import function_history
from tensorfvm.openfoam_polymesh import read_openfoam_internal_field


CSV_COLUMNS = {
    "centerplane_z0.csv.gz": ["x_L", "y_L", "p", "Ux", "Uy", "Uz", "k", "omega", "nut"],
    "wake_stations.csv.gz": ["station_x_L", "y_L", "z_L", "U_over_Uinf", "p", "k"],
    "forces_history.csv.gz": [
        "time", "Cm", "Cd", "Cl", "Cl_front", "Cl_rear",
        "pressure_fx", "pressure_fy", "pressure_fz",
        "viscous_fx", "viscous_fy", "viscous_fz",
    ],
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _mesh_sha256(case: Path) -> dict[str, str]:
    folder = case / "constant" / "polyMesh"
    return {name: _sha256(folder / name) for name in ("points", "faces", "owner", "neighbour", "boundary")}


def _latest_time(case: Path) -> int:
    times = sorted(
        int(p.name) for p in case.iterdir()
        if p.is_dir() and p.name.isdigit() and (p / "U").is_file() and (p / "p").is_file()
    )
    if not times:
        raise ValueError(f"{case}: no reconstructed numeric time with U and p")
    return times[-1]


def _read_list(path: Path) -> tuple[np.ndarray, str]:
    text = path.read_text()
    match = re.search(r"\n\s*(\d+)\s*\n\((.*?)\n\)\s*;?", text, re.S)
    if not match:
        raise ValueError(f"{path}: counted ASCII list not found")
    payload = re.sub(r"[();]", " ", match.group(2))
    values = np.fromstring(payload, sep=" ")
    return values, match.group(2)


def _read_points(path: Path) -> np.ndarray:
    values, _ = _read_list(path)
    if values.size % 3:
        raise ValueError(f"{path}: point coordinate count is not divisible by three")
    points = values.reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError(f"{path}: non-finite point")
    return points


def _read_faces(path: Path) -> tuple[np.ndarray, np.ndarray]:
    text = path.read_text()
    match = re.search(r"\n\s*(\d+)\s*\n\((.*?)\n\)\s*;?", text, re.S)
    if not match:
        raise ValueError(f"{path}: counted ASCII face list not found")
    n_faces = int(match.group(1))
    body = match.group(2)
    counts = np.fromstring(" ".join(re.findall(r"(\d+)\s*\(", body)), sep=" ", dtype=np.int64)
    if counts.size != n_faces or np.any(counts < 3):
        raise ValueError(f"{path}: invalid face count vector")
    offsets = np.empty(n_faces + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    expanded = re.sub(r"(\d+)\s*\(([^)]*)\)", r"\1 \2 ", body)
    ints = np.fromstring(expanded, sep=" ", dtype=np.int64)
    count_positions = offsets[:-1] + np.arange(n_faces, dtype=np.int64)
    keep = np.ones(ints.size, dtype=bool)
    keep[count_positions] = False
    labels = ints[keep].astype(np.int32)
    if labels.size != offsets[-1]:
        raise ValueError(f"{path}: face label count mismatch")
    return offsets, labels


def _read_labels(path: Path) -> np.ndarray:
    values, _ = _read_list(path)
    if values.size == 0:
        return np.empty(0, dtype=np.int32)
    if not np.all(values == np.floor(values)):
        raise ValueError(f"{path}: non-integer label")
    return values.astype(np.int32)


def _read_boundary(path: Path) -> dict[str, dict[str, int]]:
    text = path.read_text()
    patches = {}
    for match in re.finditer(r"(\w+)\s*\{(.*?)\}", text, re.S):
        name, body = match.group(1), match.group(2)
        start = re.search(r"\bstartFace\s+(\d+)\s*;", body)
        count = re.search(r"\bnFaces\s+(\d+)\s*;", body)
        if start and count:
            patches[name] = {"startFace": int(start.group(1)), "nFaces": int(count.group(1))}
    if "wall" not in patches:
        raise ValueError(f"{path}: wall patch not found")
    return patches


def _face_geometry(points: np.ndarray, offsets: np.ndarray, labels: np.ndarray):
    n_faces = offsets.size - 1
    centers = np.empty((n_faces, 3), dtype=float)
    areas = np.empty((n_faces, 3), dtype=float)
    for size in np.unique(np.diff(offsets)):
        ids = np.flatnonzero(np.diff(offsets) == size)
        vertices = labels[offsets[ids, None] + np.arange(size, dtype=np.int64)]
        x = points[vertices]
        anchor = x.mean(axis=1, keepdims=True)
        end = np.roll(x, -1, axis=1)
        fan = 0.5 * np.cross(x - anchor, end - anchor)
        area = fan.sum(axis=1)
        magnitude = np.linalg.norm(area, axis=1)
        if np.any(magnitude <= 0):
            raise ValueError("degenerate polyMesh face")
        weights = np.linalg.norm(fan, axis=2)
        centers[ids] = (weights[:, :, None] * (anchor + x + end)).sum(axis=1) / (3 * weights.sum(axis=1)[:, None])
        areas[ids] = area
    return centers, areas


def _cell_geometry(face_centers, face_areas, owner, neighbour):
    n_cells = int(max(owner.max(), neighbour.max() if neighbour.size else -1)) + 1
    area = np.linalg.norm(face_areas, axis=1)
    weighted = face_centers * area[:, None]
    counts = np.bincount(owner, minlength=n_cells) + np.bincount(neighbour, minlength=n_cells)
    area_sums = (np.bincount(owner, weights=area, minlength=n_cells)
                 + np.bincount(neighbour, weights=area[:neighbour.size], minlength=n_cells))
    sums = np.column_stack([
        np.bincount(owner, weights=weighted[:, j], minlength=n_cells)
        + np.bincount(neighbour, weights=weighted[:neighbour.size, j], minlength=n_cells)
        for j in range(3)
    ])
    if np.any(counts == 0) or np.any(area_sums <= 0):
        raise ValueError("polyMesh contains an unreferenced cell or invalid face area")
    centers = sums / area_sums[:, None]
    pyramid = np.einsum("ij,ij->i", face_centers, face_areas) / 3.0
    volume = np.bincount(owner, weights=pyramid, minlength=n_cells) - np.bincount(
        neighbour, weights=pyramid[:neighbour.size], minlength=n_cells)
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError("polyMesh cell volumes are non-positive or non-finite")
    return centers, volume, area


def _read_mesh(case: Path):
    folder = case / "constant" / "polyMesh"
    points = _read_points(folder / "points")
    offsets, labels = _read_faces(folder / "faces")
    owner = _read_labels(folder / "owner")
    neighbour = _read_labels(folder / "neighbour")
    patches = _read_boundary(folder / "boundary")
    if owner.size != offsets.size - 1 or neighbour.size > owner.size:
        raise ValueError("polyMesh owner/neighbour sizes are inconsistent")
    if labels.size and (labels.min() < 0 or labels.max() >= points.size):
        raise ValueError("polyMesh face vertex label out of range")
    face_centers, face_areas = _face_geometry(points, offsets, labels)
    cell_centers, cell_volumes, face_area = _cell_geometry(face_centers, face_areas, owner, neighbour)
    return dict(points=points, offsets=offsets, labels=labels, owner=owner, neighbour=neighbour,
                patches=patches, face_centers=face_centers, face_areas=face_areas,
                face_area=face_area, cell_centers=cell_centers, cell_volumes=cell_volumes)


def _read_fields(case: Path, time: int, n_cells: int):
    fields = {}
    for name, components in (("p", 1), ("U", 3), ("k", 1), ("omega", 1), ("nut", 1)):
        values = read_openfoam_internal_field(case / str(time) / name, components=components)
        if values.shape[0] != n_cells:
            raise ValueError(f"{name}: {values.shape[0]} values do not match {n_cells} cells")
        fields[name] = values
    return fields


def _read_patch_scalar(path: Path, patch: str, count: int) -> np.ndarray:
    text = path.read_text()
    match = re.search(r"\b" + re.escape(patch) + r"\s*\{(.*?)\}", text, re.S)
    if not match:
        raise ValueError(f"{path}: patch {patch!r} not found")
    body = match.group(1)
    array = re.search(r"value\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)", body, re.S)
    if array:
        values = np.fromstring(array.group(2), sep=" ")
        if values.size != int(array.group(1)) or values.size != count:
            raise ValueError(f"{path}: patch scalar size mismatch")
        return values
    uniform = re.search(r"value\s+uniform\s+([\d.eE+-]+)\s*;", body)
    if uniform:
        return np.full(count, float(uniform.group(1)))
    internal = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)", text, re.S)
    if internal and re.search(r"type\s+zeroGradient\s*;", body):
        values = np.fromstring(internal.group(2), sep=" ")
        if values.size != count:
            raise ValueError(f"{path}: internal scalar size mismatch")
        return values
    raise ValueError(f"{path}: patch {patch!r} has no explicit scalar values")


def _read_patch_vector(path: Path, patch: str, count: int) -> np.ndarray:
    text = path.read_text()
    match = re.search(r"\b" + re.escape(patch) + r"\s*\{(.*?)\}", text, re.S)
    if not match:
        raise ValueError(f"{path}: patch {patch!r} not found")
    body = match.group(1)
    array = re.search(r"value\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;", body, re.S)
    if array:
        values = np.fromstring(re.sub(r"[()]", " ", array.group(2)), sep=" ")
        if values.size != 3 * int(array.group(1)) or values.size != 3 * count:
            raise ValueError(f"{path}: patch vector size mismatch")
        return values.reshape(count, 3)
    uniform = re.search(r"value\s+uniform\s*\(([^)]*)\)\s*;", body)
    if uniform:
        value = np.fromstring(uniform.group(1), sep=" ")
        if value.size != 3:
            raise ValueError(f"{path}: invalid uniform patch vector")
        return np.tile(value, (count, 1))
    raise ValueError(f"{path}: patch {patch!r} has no explicit vector values")


def _write_csv_gz(path: Path, columns: list[str], rows: np.ndarray):
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != len(columns):
        raise ValueError(f"{path}: expected shape (n, {len(columns)}), got {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError(f"{path}: refusing to write non-finite values")
    with gzip.open(path, "wt", encoding="ascii", newline="") as stream:
        np.savetxt(stream, rows, delimiter=",", header=",".join(columns), comments="", fmt="%.12g")


def centerplane_rows(mesh, fields, x_range=(-0.3, 1.8), radius_max=1.5):
    centers = mesh["cell_centers"]
    x_axis = np.linspace(x_range[0], x_range[1], 301)
    y_axis = np.linspace(-radius_max, radius_max, 201)
    xx, yy = np.meshgrid(x_axis, y_axis, indexing="xy")
    query = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    _, nearest = cKDTree(centers).query(query, k=1, workers=1)
    ids = np.unique(nearest)
    keep = ((centers[ids, 0] >= x_range[0]) & (centers[ids, 0] <= x_range[1])
            & (np.hypot(centers[ids, 1], centers[ids, 2]) <= radius_max))
    ids = ids[keep]
    if ids.size == 0:
        raise ValueError("no cells selected for the z=0 centreplane")
    u = fields["U"][ids]
    return np.column_stack((centers[ids, 0], centers[ids, 1], fields["p"][ids], u,
                            fields["k"][ids], fields["omega"][ids], fields["nut"][ids])), ids


def _idw_query(points: np.ndarray, values: np.ndarray, query: np.ndarray, k: int = 8):
    if points.shape[0] == 1:
        return np.repeat(values, query.shape[0], axis=0)
    k = min(k, points.shape[0])
    distances, indices = cKDTree(points).query(query, k=k, workers=1)
    if k == 1:
        return values[indices]
    weights = 1.0 / np.maximum(distances, 1e-14)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("ij,ijk->ik", weights, values[indices])


def wake_rows(mesh, fields, stations=(0.978, 1.0, 1.1, 1.2, 1.5),
              grid_limit=0.4, grid_points=81):
    centers = mesh["cell_centers"]
    diameter = np.cbrt(6.0 * mesh["cell_volumes"])
    axis = np.linspace(-grid_limit, grid_limit, grid_points)
    yy, zz = np.meshgrid(axis, axis, indexing="xy")
    query = np.column_stack((yy.ravel(), zz.ravel()))
    blocks = []
    for station in stations:
        axial_distance = np.abs(centers[:, 0] - station)
        mask = axial_distance <= 0.75 * diameter
        ids = np.flatnonzero(mask)
        nearest_count = min(512, centers.shape[0])
        nearest = np.argpartition(axial_distance, nearest_count - 1)[:nearest_count]
        ids = np.unique(np.concatenate((ids, nearest)))
        points = centers[ids][:, 1:3]
        speed = np.linalg.norm(fields["U"][ids], axis=1)
        values = np.column_stack((speed, fields["p"][ids], fields["k"][ids]))
        sampled = _idw_query(points, values, query)
        blocks.append(np.column_stack((np.full(query.shape[0], station), query, sampled)))
    return np.vstack(blocks)



def _split_hull_rows(hull: np.ndarray, columns: list[str], output_dir: Path, n_parts: int = 5) -> dict:
    """Split hull Cp table into N gzip parts with headers and return manifest info."""
    import json
    import hashlib
    
    total_rows = hull.shape[0]
    rows_per_part = total_rows // n_parts
    remainder = total_rows % n_parts
    
    parts_info = []
    part_start = 0
    
    for i in range(n_parts):
        count = rows_per_part + (1 if i < remainder else 0)
        part_rows = hull[part_start:part_start + count]
        part_start += count
        
        part_filename = f"hull_cp_table.part{i:02d}.csv.gz"
        part_path = output_dir / part_filename
        
        with gzip.open(part_path, "wt", encoding="ascii", newline="") as stream:
            np.savetxt(stream, part_rows, delimiter=",", header=",".join(columns), comments="", fmt="%.12g")
        
        gz_size = part_path.stat().st_size
        sha256_gz = hashlib.sha256()
        with part_path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                sha256_gz.update(block)
        
        parts_info.append({
            "file": part_filename,
            "rows": int(count),
            "bytes": int(gz_size),
            "sha256": sha256_gz.hexdigest()
        })
    
    # Calculate original CSV sha256 for manifest (using same format as np.savetxt)
    import io
    csv_buffer = io.StringIO()
    np.savetxt(csv_buffer, hull, delimiter=",", header=",".join(columns), comments="", fmt="%.12g")
    csv_sha256 = hashlib.sha256(csv_buffer.getvalue().encode("utf-8")).hexdigest()
    
    manifest = {
        "schema": "hull-cp-table/1",
        "columns": columns,
        "total_data_rows": int(total_rows),
        "csv_sha256": csv_sha256,
        "parts": parts_info,
        "concat_rule": "concatenate parts in index order, drop the header line of every part except the first"
    }
    
    manifest_path = output_dir / "hull_cp_table.manifest.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)
    
    return manifest


def hull_rows(case: Path, time: int, mesh, fields, nu: float):
    patch = mesh["patches"]["wall"]
    start, count = patch["startFace"], patch["nFaces"]
    face_ids = np.arange(start, start + count)
    owners = mesh["owner"][face_ids]
    centers = mesh["face_centers"][face_ids]
    area_vectors = mesh["face_areas"][face_ids]
    areas = mesh["face_area"][face_ids]
    normals = area_vectors / areas[:, None]
    cell_centers = mesh["cell_centers"][owners]
    delta = centers - cell_centers
    normal_distance = np.abs(np.einsum("ij,ij->i", delta, normals))
    if np.any(normal_distance <= 0):
        raise ValueError("wall normal distance is non-positive")
    u = fields["U"][owners]
    normal_u = np.einsum("ij,ij->i", u, normals)
    tangential = u - normal_u[:, None] * normals
    cf_estimate = 2.0 * nu * np.linalg.norm(tangential, axis=1) / normal_distance
    shear_path = case / str(time) / "wallShearStress"
    cf_source = "first_cell_normal_gradient_estimate"
    if shear_path.is_file():
        shear = _read_patch_vector(shear_path, "wall", count)
        cf = 2.0 * np.linalg.norm(shear, axis=1)
        cf_source = "solver_wallShearStress_field"
    else:
        cf = cf_estimate
    yp_path = case / str(time) / "yPlus"
    yplus_source = "solver_yPlus_field"
    if yp_path.is_file():
        yplus = _read_patch_scalar(yp_path, "wall", count)
    else:
        # Consistent fallback for cases where the yPlus function object wrote
        # only its aggregate .dat file: u_tau from the same first-cell shear
        # estimate used for Cf, then y+ = u_tau*d_n/nu.
        u_tau = np.sqrt(np.maximum(cf, 0.0) / 2.0)
        yplus = u_tau * normal_distance / nu
        yplus_source = "first_cell_shear_estimate"
    theta = np.arctan2(centers[:, 2], centers[:, 1])
    rows = np.column_stack((centers[:, 0], theta, 2.0 * fields["p"][owners], cf, yplus, areas))
    return rows, dict(yplus_source=yplus_source, cf_source=cf_source, wall_faces=count,
                      yplus_min=float(yplus.min()), yplus_area_weighted_mean=float(np.average(yplus, weights=areas)),
                      yplus_max=float(yplus.max()), area_fraction_yplus_gt_100=float(areas[yplus > 100].sum() / areas.sum()))


def forces_rows(case: Path):
    coeff, _ = function_history(case, "forceCoeffs", "forceCoeffs.dat")
    forces, _ = function_history(case, "forces", "forces.dat")
    if coeff.shape[1] != 6 or forces.shape[1] != 13 or not np.array_equal(coeff[:, 0], forces[:, 0]):
        raise ValueError("forceCoeffs and forces histories are not synchronized")
    # forceCoeffs: Time Cm Cd Cl Cl_front Cl_rear
    # forces: Time pressure_xyz viscous_xyz pressure_moment_xyz viscous_moment_xyz
    rows = np.column_stack((coeff, forces[:, 1:7]))
    return rows


def _nu_from_case(case: Path) -> float:
    text = (case / "constant" / "physicalProperties").read_text()
    match = re.search(r"\bnu\s*\[[^]]+\]\s*([\d.eE+-]+)\s*;", text)
    if not match:
        raise ValueError("constant/physicalProperties: nu not found")
    nu = float(match.group(1))
    if not math.isfinite(nu) or nu <= 0:
        raise ValueError("constant/physicalProperties: invalid nu")
    return nu


def export_fields(case: Path, output: Path, time: int | None = None) -> dict:
    case = case.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    time = _latest_time(case) if time is None else int(time)
    mesh = _read_mesh(case)
    fields = _read_fields(case, time, mesh["cell_centers"].shape[0])
    center, center_ids = centerplane_rows(mesh, fields)
    wake = wake_rows(mesh, fields)
    hull, hull_meta = hull_rows(case, time, mesh, fields, _nu_from_case(case))
    forces = forces_rows(case)
    arrays = {
        "centerplane_z0.csv.gz": center,
        "wake_stations.csv.gz": wake,
        "forces_history.csv.gz": forces,
    }
    for name, rows in arrays.items():
        _write_csv_gz(output / name, CSV_COLUMNS[name], rows)
    
    # Split hull Cp table into parts
    hull_columns = ["x_L", "theta_rad", "Cp", "Cf", "yplus", "area_L2"]
    hull_manifest = _split_hull_rows(hull, hull_columns, output)
    summary = dict(
        schema_version=1,
        source_case=case.name,
        time=time,
        cells=int(mesh["cell_centers"].shape[0]),
        centerplane_cells=int(center.shape[0]),
        wake_rows=int(wake.shape[0]),
        hull_faces=int(hull.shape[0]),
        force_iterations=int(forces.shape[0]),
        mesh_sha256=_mesh_sha256(case),
        hull=hull_meta,
        files={name: dict(bytes=(output / name).stat().st_size, sha256=_sha256(output / name)) for name in arrays},
        hull_manifest=hull_manifest,
        total_bytes=sum((output / name).stat().st_size for name in arrays),
        coordinate_convention="L=U_inf=rho=1; p is kinematic pressure; Cp=2p; theta=atan2(z,y) in radians",
        sampling="cell-centred values; centreplane nearest cells to a 301x201 x-y grid on z=0; wake 8-neighbour inverse-distance interpolation",
        physical_benchmark_passed=False,
    )
    if summary["total_bytes"] > 15 * 1024 * 1024:
        raise ValueError(f"reference field dataset exceeds 15 MiB: {summary['total_bytes']} bytes")
    return summary


def write_readme(output: Path, summary: dict, metadata: dict | None = None):
    metadata = metadata or {}
    lines = [
        "# OpenFOAM 12 SUBOFF AFF-1 production reference fields",
        "",
        f"Exported (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Source time/iteration: {summary['time']}",
        f"Mesh cells: {summary['cells']:,}",
        "",
        "## Source and convergence",
        "",
        f"- Case: `{summary['source_case']}`",
        f"- Mesh SHA-256: `{json.dumps(summary['mesh_sha256'], sort_keys=True)}`",
        f"- Solver/settings: {metadata.get('solver', 'OpenFOAM Foundation 12 foamRun/incompressibleFluid; SST k-omega; SIMPLE consistent yes')}",
        f"- Convection: {metadata.get('convection', 'U bounded Gauss linearUpwindV grad(U); k/omega bounded Gauss limitedLinear 1 (second order)')}",
        f"- Convergence audit: {metadata.get('convergence_audit', 'see OF12_PROD.json and evidence/of12_prod/convergence-audit.json')}",
        f"- Continuation stages: {metadata.get('stages', 'see evidence/of12_prod/continuation-stages.json')}",
        "",
        "## Coordinates and nondimensionalization",
        "",
        "Lengths are divided by L=1, velocities by U_inf=1 and density is rho=1. "
        "`p` is OpenFOAM kinematic pressure and `Cp=2p`. Hull `theta` is "
        "`atan2(z,y)` in radians (zero on +y, pi/2 on +z).",
        "",
        "## Files",
        "",
    ]
    for name in CSV_COLUMNS:
        info = summary["files"][name]
        lines.append(f"- `{name}` — {info['bytes']:,} bytes, SHA-256 `{info['sha256']}`; columns: {', '.join(CSV_COLUMNS[name])}")
    
    # Add hull manifest info
    if "hull_manifest" in summary:
        manifest = summary["hull_manifest"]
        lines.append(f"- `hull_cp_table.manifest.json` — schema: {manifest['schema']}, total rows: {manifest['total_data_rows']:,}")
        for part in manifest["parts"]:
            lines.append(f"  - `{part['file']}` — {part['rows']:,} rows, {part['bytes']:,} bytes, SHA-256 `{part['sha256']}`")
        lines.append(f"  - Concatenation rule: {manifest['concat_rule']}")
    lines += [
        "",
        "## Sampling and error statement",
        "",
        "Centreplane rows retain cell-centred p/U/k/omega/nut and cell-centre x,y for the "
        "nearest cells to a 301x201 x-y query grid on z=0. Wake stations use an 8-neighbour inverse-distance interpolation "
        "from cells within 0.75 equivalent cell diameters of each x/L station plus the 512 axially nearest cells on an 81x81 "
        "y-z grid spanning [-0.4,0.4]. Hull Cp uses the owner-cell pressure on each wall face; "
        "Cf uses the solver wall-shear field when available, otherwise the first-cell normal-gradient estimate `2*nu*|U_t|/(U_inf^2*d_n)`. "
        f"Hull y+ source: `{summary['hull']['yplus_source']}`; Cf source: `{summary['hull']['cf_source']}`. These are compact reference "
        "samples, not a replacement for the full OpenFOAM field files. Discretization and "
        "sampling errors remain; no experimental validation pass is claimed.",
        "",
        f"Total compressed bytes: {summary['total_bytes']:,} (limit 15,728,000).",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time", type=int)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--summary-json", type=Path)
    args = parser.parse_args(argv)
    summary = export_fields(args.case, args.output, args.time)
    metadata = json.loads(args.metadata.read_text()) if args.metadata else None
    write_readme(args.output, summary, metadata)
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
