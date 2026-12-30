#!/usr/bin/env python3
"""Project SUBOFF upper-meridian taps onto hull facets and compute Cp metrics.

The wall CSV is an evidence interchange format produced by cp_taps_run.py.
Each row is one triangle of a hull face and carries that face's Cp and y+.
No pressure offset is fitted and no experimental value is altered.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tensorfvm.suboff_geometry import radius  # noqa: E402

ZERO_RELATIVE_CP = 0.01
WALL_COLUMNS = {
    "face_id", "tri_id", "x0", "y0", "z0", "x1", "y1", "z1",
    "x2", "y2", "z2", "Cp", "yplus", "area_L2",
}


def read_taps(path: Path) -> list[dict]:
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"tap_id", "x_L", "azimuth_deg", "Cp_ref", "source_line"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"tap table lacks columns: {sorted(required-set(reader.fieldnames or []))}")
        rows = list(reader)
    if len(rows) != 19:
        raise ValueError(f"expected 19 experimental taps, found {len(rows)}")
    taps = []
    for row in rows:
        tap = {
            "tap_id": int(row["tap_id"]),
            "x_L": float(row["x_L"]),
            "azimuth_deg": float(row["azimuth_deg"]),
            "Cp_ref": float(row["Cp_ref"]),
            "source_line": int(row["source_line"]),
        }
        for name in ("Cp_measured", "dCp_empty_tunnel", "correction_residual"):
            if name in row:
                tap[name] = float(row[name])
        if "meridian" in row:
            tap["meridian"] = row["meridian"]
        if not all(math.isfinite(tap[k]) for k in ("x_L", "azimuth_deg", "Cp_ref")):
            raise ValueError("non-finite tap value")
        if not 0.0 <= tap["x_L"] <= 1.0:
            raise ValueError("tap x/L outside [0,1]")
        taps.append(tap)
    if len({tap["tap_id"] for tap in taps}) != 19 or len({tap["x_L"] for tap in taps}) != 19:
        raise ValueError("duplicate tap id or x/L")
    return sorted(taps, key=lambda tap: tap["x_L"])


def read_hull_wall(path: Path) -> dict[str, np.ndarray]:
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        if not WALL_COLUMNS <= set(reader.fieldnames or []):
            raise ValueError(f"wall evidence lacks columns: {sorted(WALL_COLUMNS-set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError("empty hull wall evidence")
    data = {name: np.array([float(row[name]) for row in rows], dtype=float)
            for name in WALL_COLUMNS}
    if not np.isfinite(np.column_stack([data[name] for name in WALL_COLUMNS])).all():
        raise ValueError("non-finite hull wall evidence")
    triangles = np.stack([
        np.column_stack([data[f"x{i}"], data[f"y{i}"], data[f"z{i}"]])
        for i in range(3)
    ], axis=1)
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    areas = 0.5*np.linalg.norm(cross, axis=1)
    if np.any(areas <= 0) or not np.allclose(areas, data["area_L2"], rtol=1e-10, atol=1e-14):
        raise ValueError("degenerate triangle or inconsistent area_L2")
    if np.any(data["yplus"] < 0):
        raise ValueError("negative y+")
    data["triangles"] = triangles
    return data


def _closest_on_triangles(point: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return closest points and distances for one point against many triangles."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b-a, c-a, point-a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = point-b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    vc = d1*d4-d3*d2
    vb = d3*d2-d1*d4
    va = d1*d2-d3*d4
    inside = (vc >= 0) & (vb >= 0) & (va >= 0)
    denom = va+vb+vc
    safe = np.where(inside & (denom > 0), denom, 1.0)
    v = np.where(inside, vb/safe, 0.0)
    w = np.where(inside, vc/safe, 0.0)
    projected = a+v[:, None]*ab+w[:, None]*ac

    def segment(p0, p1):
        edge = p1-p0
        t = np.einsum("ij,ij->i", point-p0, edge)/np.einsum("ij,ij->i", edge, edge)
        t = np.clip(t, 0.0, 1.0)
        q = p0+t[:, None]*edge
        return q, np.linalg.norm(point-q, axis=1)

    candidates = [(projected, np.linalg.norm(point-projected, axis=1))]
    for p0, p1 in ((a, b), (b, c), (c, a)):
        candidates.append(segment(p0, p1))
    points = np.stack([item[0] for item in candidates])
    distances = np.stack([item[1] for item in candidates])
    choice = np.argmin(distances, axis=0)
    columns = np.arange(len(triangles))
    return points[choice, columns], distances[choice, columns]


def project_taps(wall: dict[str, np.ndarray], taps: list[dict], *, max_distance: float = 0.01,
                 zero_relative_cp: float = ZERO_RELATIVE_CP) -> dict:
    if max_distance <= 0 or zero_relative_cp < 0:
        raise ValueError("invalid projection or zero-Cp threshold")
    points = []
    for tap in taps:
        angle = math.radians(tap["azimuth_deg"])
        r = float(radius(tap["x_L"]))
        target = np.array([tap["x_L"], r*math.cos(angle), r*math.sin(angle)])
        projected, distances = _closest_on_triangles(target, wall["triangles"])
        index = int(np.argmin(distances))
        distance = float(distances[index])
        if not math.isfinite(distance) or distance > max_distance:
            raise ValueError(
                f"tap {tap['tap_id']} missing from hull evidence: projection distance {distance:.9g} L "
                f"exceeds {max_distance:.9g} L")
        cp = float(wall["Cp"][index])
        ref = tap["Cp_ref"]
        delta = cp-ref
        points.append({
            **tap,
            "target_L": target.tolist(),
            "projected_L": projected[index].tolist(),
            "projection_distance_L": distance,
            "face_id": int(wall["face_id"][index]),
            "tri_id": int(wall["tri_id"][index]),
            "yplus": float(wall["yplus"][index]),
            "Cp_calc": cp,
            "delta_Cp": delta,
            "abs_delta_Cp": abs(delta),
            "relative_error": None if abs(ref) < zero_relative_cp else delta/ref,
        })
    calc = np.array([point["Cp_calc"] for point in points])
    ref = np.array([point["Cp_ref"] for point in points])
    delta = calc-ref
    norm_ref = float(np.linalg.norm(ref))
    if norm_ref == 0:
        raise ValueError("zero experimental Cp norm")
    metrics = {
        "n_taps": len(points),
        "relative_L2": float(np.linalg.norm(delta)/norm_ref),
        "absolute_RMSE": float(np.sqrt(np.mean(delta**2))),
        "max_absolute_difference": float(np.max(np.abs(delta))),
        "max_projection_distance_L": max(point["projection_distance_L"] for point in points),
        "zero_relative_Cp_threshold": zero_relative_cp,
        "relative_error_suppressed_at": [point["tap_id"] for point in points
                                          if point["relative_error"] is None],
        "nominal_only": True,
        "physical_validation_passed": False,
        "three_percent_gate_determinable": False,
        "reason": "Candidate reference has not completed primary-table audit; conservative norm uncertainty bound is 11.9643%.",
    }
    return {"points": points, "metrics": metrics}


def compare_walls(baseline: dict[str, np.ndarray], candidate: dict[str, np.ndarray],
                  taps: list[dict], *, max_distance: float = 0.01) -> dict:
    """Same-tap solver parity; no experimental reference enters this metric."""
    left = project_taps(baseline, taps, max_distance=max_distance)
    right = project_taps(candidate, taps, max_distance=max_distance)
    a = np.array([point["Cp_calc"] for point in left["points"]])
    b = np.array([point["Cp_calc"] for point in right["points"]])
    delta = b-a
    return {
        "n_taps": len(taps),
        "relative_L2": float(np.linalg.norm(delta)/np.linalg.norm(a)),
        "absolute_RMSE": float(np.sqrt(np.mean(delta**2))),
        "max_absolute_difference": float(np.max(np.abs(delta))),
        "points": [{"tap_id": tap["tap_id"], "Cp_baseline": float(x), "Cp_candidate": float(y),
                    "delta_Cp": float(y-x)} for tap, x, y in zip(taps, a, b)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taps", type=Path, required=True)
    parser.add_argument("--wall", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-distance", type=float, default=0.01)
    args = parser.parse_args()
    result = project_taps(read_hull_wall(args.wall), read_taps(args.taps),
                          max_distance=args.max_distance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
